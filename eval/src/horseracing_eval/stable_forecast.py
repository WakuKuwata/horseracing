"""Read contract for JRDB forecasts that do not use the race's market prices."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

from .eve_forecast import HORSE_ID, JST, RACE_ID
from .source_exclusive180 import digest, require

# v33's values plus the stage fitted on finish order; and the July v24 carried over 2027-H1 (parent v16).
OUTCOME_STAGE_MODEL = "jrdb-stable-pl-flat-outcome-stage-v34"
# v34 with top 2 / top 3 moved by their own stages (win unchanged).
PLACE_STAGE_MODEL = "jrdb-stable-pl-flat-place-stage-v35"
# v35 moved by the comments on each runner's last three runs.
TEXT_STAGE_MODEL = "jrdb-stable-pl-flat-past-comments-v36"
# v36 moved by how far the market and the forecast disagreed in the past races of the horse, jockey and trainer.
CARRY_STAGE_MODEL = "jrdb-stable-pl-flat-past-gap-v38"
# v36 moved by the gaps of v38 and by the past runs, each weighed by how close it is to today's race.
RUN_POOL_MODEL = "jrdb-stable-pl-flat-past-runs-v40"
# The same past runs read deeper: more of what happened in each, and its combinations with today's race.
RUN_READING_MODEL = "jrdb-stable-pl-flat-run-reading-v42"
# v42's reading with its weights and trees learned from 2012 on instead of 2019.
RUN_YEARS_MODEL = "jrdb-stable-pl-flat-run-years-v44"
# v44 moved by an ability solved over every horse's past runs at once (no price of the day).
ABILITY_MODEL = "jrdb-stable-pl-flat-ability-v48"
# v48's ability solved with the jockey and the trainer apart from the horse (no price of the day).
PEOPLE_MODEL = "jrdb-stable-pl-flat-people-v50"
# v50 with its three probabilities moved by the night's forecast of the six old models (no price of the day).
OLD_MIX_MODEL = "jrdb-stable-pl-flat-old-mix-v54"
# v54 with its three probabilities moved by a small neural net over the race and the past runs (no price of the day).
RACE_NET_MODEL = "jrdb-stable-pl-flat-race-net-v56"
FLAT_EXTENDED_MODEL = "jrdb-stable-pl-flat-extended-2027h1-v26"
DIRT_EXACT_MODEL = "jrdb-stable-pl-flat-dirt-exact-v33"
DIRT_PODIUM_MODEL = "jrdb-stable-pl-flat-dirt-podium-v32"
TURF_PODIUM_MODEL = "jrdb-stable-pl-flat-turf-podium-v31"
DIRT_ROLLING_MODEL = "jrdb-stable-pl-flat-dirt-retention-v30"
TURF_ROLLING_MODEL = "jrdb-stable-pl-flat-turf-all3-v29"
SCHEMA = "jrdb-stable-forecast-v1"
MODEL = "jrdb-stable-pl-300-place-v1"
REFINED_MODEL = "jrdb-stable-pl-600-pace-workout-v2"
TURF_MODEL = "jrdb-stable-pl-600-pace-workout-turf40-v3"
SURFACE_MODEL = "jrdb-stable-pl-600-pace-workout-turf40-dirt25-v4"
DISTANCE_MODEL = "jrdb-stable-pl-600-turf40-dirt-distance-v5"
SEASON_MODEL = "jrdb-stable-pl-600-turf40-dirt-season125-v6"
TURF_IDENTITY_MODEL = "jrdb-stable-pl-600-turf-identity20-dirt-season125-v7"
DIRT_DRAW_MODEL = "jrdb-stable-pl-600-turf-identity20-dirt-season125-draw40-v8"
DIRT_PACE_MODEL = "jrdb-stable-pl-600-turf-identity20-dirt-season125-draw40-pace45-v9"
TURF_CLOCK_MODEL = "jrdb-stable-pl-600-turf-clock75-dirt-season125-draw40-pace45-v10"
DIRT_OPPONENT_MODEL = "jrdb-stable-pl-600-turf-clock75-dirt-opponent65-v11"
DIRT_OPPONENT_WEIGHT_MODEL = "jrdb-stable-pl-600-turf-clock75-dirt-opponent95-v12"
FLAT_RECENT_TEACHER_MODEL = "jrdb-stable-pl-600-turf-matchup80-dirt-incident35-v13"
TURF_MATCHUP_AMPLIFIED_MODEL = "jrdb-stable-pl-600-turf-matchup160-dirt-incident35-v14"
TURF_CONNECTION_MODEL = "jrdb-stable-pl-600-turf-connection80-dirt-incident35-v15"
TURF_CLOCK_PROFILE_MODEL = "jrdb-stable-pl-600-turf-clockprofile80-dirt-incident35-v16"
FLAT_ANNUAL_MODEL = "jrdb-stable-pl-flat-annual-adopted-v17"
FLAT_PEER_MODEL = "jrdb-stable-pl-flat-annual-peer-v18"
FLAT_CONNECTION_MODEL = "jrdb-stable-pl-flat-annual-connections-v19"
FLAT_CONNECTION_HISTORY_MODEL = "jrdb-stable-pl-flat-annual-connection-history-v20"
FLAT_UKC_AGE_MODEL = "jrdb-stable-pl-flat-annual-ukc-age-v21"
FLAT_TURN_SPECIALIST_MODEL = "jrdb-stable-pl-flat-annual-turn-specialist-v23"
FLAT_EXPOSURE_SPECIALIST_MODEL = "jrdb-stable-pl-flat-annual-exposure-specialist-v24"
OBSTACLE_MODEL = "jrdb-stable-pl-obstacle-v1"
OBSTACLE_IDM_MODEL = "jrdb-stable-pl-obstacle-idm-v2"
OBSTACLE_CLOCK_MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-v3"
OBSTACLE_FORM_MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-form-v4"
OBSTACLE_SUPPORT_MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-form-support-v5"
OBSTACLE_SHIFT_MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-form-support-shift65-v6"
OBSTACLE_COLLATERAL_MODEL = "jrdb-stable-pl-obstacle-collateral-flat20-v7"
OBSTACLE_HALFYEAR_MODEL = "jrdb-stable-pl-obstacle-halfyear-v8"
OBSTACLE_FIELD_MODEL = "jrdb-stable-pl-obstacle-field-v9"
# v9 on a foundation that also reads the day's JRDB indices (KYI).
OBSTACLE_INDEX_MODEL = "jrdb-stable-pl-obstacle-day-index-v10"
OBSTACLE_MODELS = {OBSTACLE_INDEX_MODEL, OBSTACLE_FIELD_MODEL, OBSTACLE_MODEL, OBSTACLE_IDM_MODEL, OBSTACLE_CLOCK_MODEL, OBSTACLE_FORM_MODEL, OBSTACLE_SUPPORT_MODEL, OBSTACLE_SHIFT_MODEL, OBSTACLE_COLLATERAL_MODEL, OBSTACLE_HALFYEAR_MODEL}
OBSTACLE_TRACK_CODE = 3
VERSIONED_MODELS = {
    RACE_NET_MODEL,
    OLD_MIX_MODEL,
    PEOPLE_MODEL,
    ABILITY_MODEL,
    RUN_YEARS_MODEL,
    RUN_READING_MODEL,
    RUN_POOL_MODEL,
    CARRY_STAGE_MODEL,
    TEXT_STAGE_MODEL,
    PLACE_STAGE_MODEL,
    OUTCOME_STAGE_MODEL,
    FLAT_EXTENDED_MODEL,
    DIRT_EXACT_MODEL,
    DIRT_PODIUM_MODEL,
    TURF_PODIUM_MODEL,
    DIRT_ROLLING_MODEL,
    TURF_ROLLING_MODEL,
    REFINED_MODEL, TURF_MODEL, SURFACE_MODEL, DISTANCE_MODEL, SEASON_MODEL, TURF_IDENTITY_MODEL,
    DIRT_DRAW_MODEL, DIRT_PACE_MODEL, TURF_CLOCK_MODEL, DIRT_OPPONENT_MODEL, DIRT_OPPONENT_WEIGHT_MODEL,
    FLAT_RECENT_TEACHER_MODEL, TURF_MATCHUP_AMPLIFIED_MODEL, TURF_CONNECTION_MODEL,
    TURF_CLOCK_PROFILE_MODEL, FLAT_ANNUAL_MODEL, FLAT_PEER_MODEL, FLAT_CONNECTION_MODEL,
    FLAT_CONNECTION_HISTORY_MODEL, FLAT_UKC_AGE_MODEL, FLAT_TURN_SPECIALIST_MODEL,
    FLAT_EXPOSURE_SPECIALIST_MODEL,
    *OBSTACLE_MODELS,
}
PROBABILITIES = ("win_probability", "top2_probability", "top3_probability")
SHA = re.compile(r"[0-9a-f]{64}")


def artifact_root(root: Path) -> Path:
    return root / "artifacts/source-exclusive180/stable-forecast"


def forecast_path(root: Path, day: dt.date, race_id: str, *, model=MODEL) -> Path:
    require(RACE_ID.fullmatch(race_id), "STABLE_RACE_ID_INVALID")
    directory = artifact_root(root) / day.isoformat()
    if model in VERSIONED_MODELS:
        directory = directory / model
    else:
        require(model == MODEL, "STABLE_MODEL_INVALID")
    return directory / f"{race_id}.json"


def refined_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / REFINED_MODEL / "manifest.json"


def turf_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / TURF_MODEL / "manifest.json"


def surface_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / SURFACE_MODEL / "manifest.json"


def distance_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / DISTANCE_MODEL / "manifest.json"


def season_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / SEASON_MODEL / "manifest.json"


def turf_identity_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / TURF_IDENTITY_MODEL / "manifest.json"


def dirt_draw_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / DIRT_DRAW_MODEL / "manifest.json"


def dirt_pace_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / DIRT_PACE_MODEL / "manifest.json"


def turf_clock_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / TURF_CLOCK_MODEL / "manifest.json"


def dirt_opponent_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / DIRT_OPPONENT_MODEL / "manifest.json"


def dirt_opponent_weight_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / DIRT_OPPONENT_WEIGHT_MODEL / "manifest.json"


def flat_recent_teacher_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_RECENT_TEACHER_MODEL / "manifest.json"


def turf_matchup_amplified_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / TURF_MATCHUP_AMPLIFIED_MODEL / "manifest.json"


def turf_connection_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / TURF_CONNECTION_MODEL / "manifest.json"


def turf_clock_profile_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / TURF_CLOCK_PROFILE_MODEL / "manifest.json"


def flat_annual_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_ANNUAL_MODEL / "manifest.json"


def flat_annual_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-annual-active.json"


def flat_peer_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_PEER_MODEL / "manifest.json"


def flat_peer_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-peer-active.json"


def flat_connection_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_CONNECTION_MODEL / "manifest.json"


def flat_connection_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-connection-active.json"


def flat_connection_history_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_CONNECTION_HISTORY_MODEL / "manifest.json"


def flat_connection_history_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-connection-history-active.json"


def flat_ukc_age_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_UKC_AGE_MODEL / "manifest.json"


def flat_ukc_age_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-ukc-age-active.json"


def flat_turn_specialist_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_TURN_SPECIALIST_MODEL / "manifest.json"


def flat_turn_specialist_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-turn-specialist-active.json"


def flat_exposure_specialist_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / FLAT_EXPOSURE_SPECIALIST_MODEL / "manifest.json"


def flat_exposure_specialist_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-exposure-specialist-active.json"


def flat_turn_specialist_activation(root: Path, *, now):
    return _surface_activation(flat_turn_specialist_activation_path(root), FLAT_TURN_SPECIALIST_MODEL, now=now)


def flat_ukc_age_activation(root: Path, *, now):
    return _surface_activation(flat_ukc_age_activation_path(root), FLAT_UKC_AGE_MODEL, now=now)


def flat_annual_activation(root: Path, *, now):
    return _surface_activation(flat_annual_activation_path(root), FLAT_ANNUAL_MODEL, now=now)


def flat_peer_activation(root: Path, *, now):
    return _surface_activation(flat_peer_activation_path(root), FLAT_PEER_MODEL, now=now)


def flat_connection_activation(root: Path, *, now):
    return _surface_activation(flat_connection_activation_path(root), FLAT_CONNECTION_MODEL, now=now)


def flat_connection_history_activation(root: Path, *, now):
    return _surface_activation(
        flat_connection_history_activation_path(root), FLAT_CONNECTION_HISTORY_MODEL, now=now
    )


def obstacle_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_MODEL / "manifest.json"


def obstacle_idm_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_IDM_MODEL / "manifest.json"


def obstacle_clock_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_CLOCK_MODEL / "manifest.json"


def obstacle_form_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_FORM_MODEL / "manifest.json"


def obstacle_support_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_SUPPORT_MODEL / "manifest.json"


def obstacle_shift_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_SHIFT_MODEL / "manifest.json"


def obstacle_collateral_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_COLLATERAL_MODEL / "manifest.json"


def obstacle_halfyear_release_path(root: Path) -> Path:
    return artifact_root(root) / "releases" / OBSTACLE_HALFYEAR_MODEL / "manifest.json"


def obstacle_halfyear_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-halfyear-active.json"


def obstacle_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-active.json"


def obstacle_idm_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-idm-active.json"


def obstacle_clock_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-clock-active.json"


def obstacle_form_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-form-active.json"


def obstacle_support_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-support-active.json"


def obstacle_shift_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-shift-active.json"


def obstacle_collateral_activation_path(root: Path) -> Path:
    return artifact_root(root) / "obstacle-collateral-active.json"


def is_obstacle(track_type):
    return track_type in ("障", "障害")


def obstacle_activation(root: Path, *, now):
    path = obstacle_activation_path(root)
    require(not any(p.is_symlink() for p in (path, *path.parents)), "STABLE_OBSTACLE_ACTIVE_PATH_INVALID")
    try:
        require(path.stat().st_size <= 4096, "STABLE_OBSTACLE_ACTIVE_INVALID")
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    at = _instant(value["activated_at"])
    require(
        value["model_version"] == OBSTACLE_MODEL
        and type(value["track_code"]) is int and value["track_code"] == OBSTACLE_TRACK_CODE
        and SHA.fullmatch(value["release_sha"])
        and value["active_sha"] == digest({k: v for k, v in value.items() if k != "active_sha"})
        and at <= now and dt.date.fromisoformat(value["effective_date"]) > at.astimezone(JST).date(),
        "STABLE_OBSTACLE_ACTIVE_INVALID",
    )
    return value


def obstacle_idm_activation(root: Path, *, now):
    return _surface_activation(obstacle_idm_activation_path(root), OBSTACLE_IDM_MODEL, now=now)


def obstacle_clock_activation(root: Path, *, now):
    return _surface_activation(obstacle_clock_activation_path(root), OBSTACLE_CLOCK_MODEL, now=now)


def obstacle_form_activation(root: Path, *, now):
    return _surface_activation(obstacle_form_activation_path(root), OBSTACLE_FORM_MODEL, now=now)


def obstacle_support_activation(root: Path, *, now):
    return _surface_activation(obstacle_support_activation_path(root), OBSTACLE_SUPPORT_MODEL, now=now)


def obstacle_shift_activation(root: Path, *, now):
    return _surface_activation(obstacle_shift_activation_path(root), OBSTACLE_SHIFT_MODEL, now=now)


def obstacle_collateral_activation(root: Path, *, now):
    return _surface_activation(obstacle_collateral_activation_path(root), OBSTACLE_COLLATERAL_MODEL, now=now)


def obstacle_halfyear_activation(root: Path, *, now):
    value = _surface_activation(obstacle_halfyear_activation_path(root), OBSTACLE_HALFYEAR_MODEL, now=now)
    if value is not None:
        require(
            SHA.fullmatch(value["obstacle_collateral_release_sha"])
            and type(value["track_code"]) is int and value["track_code"] == OBSTACLE_TRACK_CODE
            and dt.date.fromisoformat(value["effective_date"]) < dt.date.fromisoformat(value["valid_until"]),
            "STABLE_OBSTACLE_HALFYEAR_ACTIVE_INVALID",
        )
    return value


def obstacle_extended_path(root, day, kind):
    """The dated records that keep the unchanged v8 release in use after its own half-year."""
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / (OBSTACLE_HALFYEAR_MODEL + "-extended") / start.isoformat() / (kind + ".json")


def obstacle_extended_for(root, day, *, now):
    return _rolling_for(root, day, obstacle_extended_path, OBSTACLE_HALFYEAR_MODEL, "OBSTACLE_EXTENDED", now)


def obstacle_field_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / OBSTACLE_FIELD_MODEL / start.isoformat() / (kind + ".json")


def obstacle_index_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / OBSTACLE_INDEX_MODEL / start.isoformat() / (kind + ".json")


def obstacle_release_for(root: Path, day: dt.date, *, now):
    parent = obstacle_index_parent_for(root, day, now=now)
    indexed = _rolling_for(root, day, obstacle_index_path, OBSTACLE_INDEX_MODEL, "OBSTACLE_INDEX", now)
    if indexed is None:
        return parent
    require(parent is not None and parent["model_version"] == indexed["parent_model"] == OBSTACLE_FIELD_MODEL
            and parent["release_sha"] == indexed["parent_release_sha"]
            and parent["base_release_sha"] == indexed["base_release_sha"]
            and parent["valid_until"] == indexed["valid_until"]
            and type(indexed["track_code"]) is int and indexed["track_code"] == OBSTACLE_TRACK_CODE,
            "STABLE_OBSTACLE_INDEX_PARENT_CHANGED")
    return indexed


def obstacle_index_parent_for(root: Path, day: dt.date, *, now):
    parent = obstacle_parent_for(root, day, now=now)
    rolling = _rolling_for(root, day, obstacle_field_path, OBSTACLE_FIELD_MODEL, "OBSTACLE", now)
    if rolling is None:
        return parent
    require(parent is not None and parent["model_version"] == rolling["parent_model"] == OBSTACLE_HALFYEAR_MODEL
            and parent["release_sha"] == rolling["parent_release_sha"]
            and parent["base_release_sha"] == rolling["base_release_sha"]
            and parent["valid_until"] == rolling["valid_until"]
            and rolling["track_code"] == OBSTACLE_TRACK_CODE,
            "STABLE_OBSTACLE_FIELD_PARENT_CHANGED")
    return rolling


def obstacle_parent_for(root: Path, day: dt.date, *, now):
    active = obstacle_activation(root, now=now)
    idm = obstacle_idm_activation(root, now=now)
    clock = obstacle_clock_activation(root, now=now)
    form = obstacle_form_activation(root, now=now)
    support = obstacle_support_activation(root, now=now)
    shift = obstacle_shift_activation(root, now=now)
    collateral = obstacle_collateral_activation(root, now=now)
    halfyear = obstacle_halfyear_activation(root, now=now)
    extended = obstacle_extended_for(root, day, now=now)
    if extended is not None:
        require(halfyear is not None and halfyear["valid_until"] <= extended["effective_date"]
                and extended["release_sha"] == halfyear["release_sha"]
                and extended["base_release_sha"] == halfyear["base_release_sha"]
                and extended["obstacle_collateral_release_sha"] == halfyear["obstacle_collateral_release_sha"]
                and type(extended["track_code"]) is int and extended["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_EXTENDED_RELEASE_CHANGED")
        halfyear = extended
    use_base = active is not None and day >= dt.date.fromisoformat(active["effective_date"])
    use_idm = idm is not None and day >= dt.date.fromisoformat(idm["effective_date"])
    use_clock = clock is not None and day >= dt.date.fromisoformat(clock["effective_date"])
    if use_idm:
        require(use_base and idm["base_release_sha"] == active["release_sha"]
                and type(idm.get("track_code")) is int and idm["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_IDM_PARENT_RELEASE_CHANGED")
    if use_clock:
        require(use_idm and clock["obstacle_idm_release_sha"] == idm["release_sha"]
                and clock["base_release_sha"] == idm["base_release_sha"]
                and type(clock.get("track_code")) is int and clock["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_CLOCK_PARENT_RELEASE_CHANGED")
    use_form = form is not None and day >= dt.date.fromisoformat(form["effective_date"])
    if use_form:
        require(use_clock and form["obstacle_clock_release_sha"] == clock["release_sha"]
                and form["base_release_sha"] == clock["base_release_sha"]
                and type(form.get("track_code")) is int and form["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_FORM_PARENT_RELEASE_CHANGED")
    use_support = support is not None and day >= dt.date.fromisoformat(support["effective_date"])
    if use_support:
        require(use_form and support["obstacle_form_release_sha"] == form["release_sha"]
                and support["base_release_sha"] == form["base_release_sha"]
                and type(support.get("track_code")) is int and support["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_SUPPORT_PARENT_RELEASE_CHANGED")
    use_shift = shift is not None and day >= dt.date.fromisoformat(shift["effective_date"])
    if use_shift:
        require(use_support and shift["obstacle_support_release_sha"] == support["release_sha"]
                and shift["base_release_sha"] == support["base_release_sha"]
                and type(shift.get("track_code")) is int and shift["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_SHIFT_PARENT_RELEASE_CHANGED")
    if collateral is not None and day >= dt.date.fromisoformat(collateral["effective_date"]):
        require(use_shift and collateral["obstacle_shift_release_sha"] == shift["release_sha"]
                and collateral["base_release_sha"] == shift["base_release_sha"]
                and type(collateral.get("track_code")) is int and collateral["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_COLLATERAL_PARENT_RELEASE_CHANGED")
        if halfyear is not None and dt.date.fromisoformat(halfyear["effective_date"]) <= day < dt.date.fromisoformat(halfyear["valid_until"]):
            require(
                halfyear["obstacle_collateral_release_sha"] == collateral["release_sha"]
                and halfyear["base_release_sha"] == collateral["base_release_sha"],
                "STABLE_OBSTACLE_HALFYEAR_PARENT_RELEASE_CHANGED",
            )
            return halfyear
        return collateral
    require(
        halfyear is None or not dt.date.fromisoformat(halfyear["effective_date"]) <= day < dt.date.fromisoformat(halfyear["valid_until"]),
        "STABLE_OBSTACLE_HALFYEAR_PARENT_RELEASE_MISSING",
    )
    if use_shift:
        return shift
    if use_support:
        return support
    if use_form:
        return form
    if use_clock:
        return clock
    if use_idm:
        return idm
    return active if use_base else None


def active_release(root: Path, *, now):
    path = artifact_root(root) / "active.json"
    require(not any(p.is_symlink() for p in (path, *path.parents)), "STABLE_ACTIVE_PATH_INVALID")
    try:
        if path.stat().st_size > 4096:
            raise ValueError("STABLE_ACTIVE_RECEIPT_INVALID")
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    require(
        value["model_version"] == REFINED_MODEL
        and SHA.fullmatch(value["release_sha"])
        and value["active_sha"] == digest({k: v for k, v in value.items() if k != "active_sha"})
        and _instant(value["activated_at"]) <= now,
        "STABLE_ACTIVE_RECEIPT_INVALID",
    )
    return value


def _instant(value):
    at = dt.datetime.fromisoformat(value)
    require(at.utcoffset() is not None, "STABLE_TIME_INVALID")
    return at


def turf_activation_path(root: Path) -> Path:
    return artifact_root(root) / "turf-active.json"


def turf_activation(root: Path, *, now):
    return _surface_activation(turf_activation_path(root), TURF_MODEL, now=now)


def surface_activation_path(root: Path) -> Path:
    return artifact_root(root) / "surface-active.json"


def surface_activation(root: Path, *, now):
    return _surface_activation(surface_activation_path(root), SURFACE_MODEL, now=now)


def distance_activation_path(root: Path) -> Path:
    return artifact_root(root) / "dirt-distance-active.json"


def distance_activation(root: Path, *, now):
    return _surface_activation(distance_activation_path(root), DISTANCE_MODEL, now=now)


def season_activation_path(root: Path) -> Path:
    return artifact_root(root) / "dirt-season-active.json"


def season_activation(root: Path, *, now):
    return _surface_activation(season_activation_path(root), SEASON_MODEL, now=now)


def turf_identity_activation_path(root: Path) -> Path:
    return artifact_root(root) / "turf-identity-active.json"


def turf_identity_activation(root: Path, *, now):
    return _surface_activation(turf_identity_activation_path(root), TURF_IDENTITY_MODEL, now=now)


def dirt_draw_activation_path(root: Path) -> Path:
    return artifact_root(root) / "dirt-draw-active.json"


def dirt_draw_activation(root: Path, *, now):
    return _surface_activation(dirt_draw_activation_path(root), DIRT_DRAW_MODEL, now=now)


def dirt_pace_activation_path(root: Path) -> Path:
    return artifact_root(root) / "dirt-pace-active.json"


def dirt_pace_activation(root: Path, *, now):
    return _surface_activation(dirt_pace_activation_path(root), DIRT_PACE_MODEL, now=now)


def turf_clock_activation_path(root: Path) -> Path:
    return artifact_root(root) / "turf-clock-active.json"


def turf_clock_activation(root: Path, *, now):
    return _surface_activation(turf_clock_activation_path(root), TURF_CLOCK_MODEL, now=now)


def dirt_opponent_activation_path(root: Path) -> Path:
    return artifact_root(root) / "dirt-opponent-active.json"


def dirt_opponent_activation(root: Path, *, now):
    return _surface_activation(dirt_opponent_activation_path(root), DIRT_OPPONENT_MODEL, now=now)


def dirt_opponent_weight_activation_path(root: Path) -> Path:
    return artifact_root(root) / "dirt-opponent-weight-active.json"


def dirt_opponent_weight_activation(root: Path, *, now):
    return _surface_activation(dirt_opponent_weight_activation_path(root), DIRT_OPPONENT_WEIGHT_MODEL, now=now)


def flat_recent_teacher_activation_path(root: Path) -> Path:
    return artifact_root(root) / "flat-recent-teacher-active.json"


def flat_recent_teacher_activation(root: Path, *, now):
    return _surface_activation(flat_recent_teacher_activation_path(root), FLAT_RECENT_TEACHER_MODEL, now=now)


def turf_matchup_amplified_activation_path(root: Path) -> Path:
    return artifact_root(root) / "turf-matchup-amplified-active.json"


def turf_matchup_amplified_activation(root: Path, *, now):
    return _surface_activation(turf_matchup_amplified_activation_path(root), TURF_MATCHUP_AMPLIFIED_MODEL, now=now)


def turf_connection_activation_path(root: Path) -> Path:
    return artifact_root(root) / "turf-connection-active.json"


def turf_connection_activation(root: Path, *, now):
    return _surface_activation(turf_connection_activation_path(root), TURF_CONNECTION_MODEL, now=now)


def turf_clock_profile_activation_path(root: Path) -> Path:
    return artifact_root(root) / "turf-clock-profile-active.json"


def turf_clock_profile_activation(root: Path, *, now):
    return _surface_activation(turf_clock_profile_activation_path(root), TURF_CLOCK_PROFILE_MODEL, now=now)


def _surface_activation(path, model, *, now, for_day=None):
    require(
        not any(p.is_symlink() for p in (path, *path.parents)),
        "STABLE_SURFACE_ACTIVE_PATH_INVALID",
    )
    try:
        require(path.stat().st_size <= 4096, "STABLE_SURFACE_ACTIVE_INVALID")
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    at = _instant(value["activated_at"])
    require(
        value["model_version"] == model
        and SHA.fullmatch(value["release_sha"])
        and SHA.fullmatch(value["base_release_sha"])
        and value["active_sha"] == digest({k: v for k, v in value.items() if k != "active_sha"})
        and (at <= now or (for_day is not None and for_day < dt.date.fromisoformat(value["effective_date"])))
        and dt.date.fromisoformat(value["effective_date"]) > at.astimezone(JST).date(),
        "STABLE_SURFACE_ACTIVE_INVALID",
    )
    return value


def turf_rolling_window(day):
    start = dt.date(day.year, 1 if day.month <= 6 else 7, 1)
    return start, dt.date(day.year, 7, 1) if day.month <= 6 else dt.date(day.year + 1, 1, 1)


def turf_rolling_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / TURF_ROLLING_MODEL / start.isoformat() / (kind + ".json")


def dirt_rolling_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / DIRT_ROLLING_MODEL / start.isoformat() / (kind + ".json")


def turf_rolling_for(root, day, *, now):
    return _rolling_for(root, day, turf_rolling_path, TURF_ROLLING_MODEL, "TURF", now)


def dirt_rolling_for(root, day, *, now):
    return _rolling_for(root, day, dirt_rolling_path, DIRT_ROLLING_MODEL, "DIRT", now)


def _rolling_for(root, day, path, model, surface, now):
    record = _surface_activation(path(root, day, "active"), model, now=now, for_day=day)
    if record is None:
        return None
    start, end = turf_rolling_window(day)
    first = dt.date.fromisoformat(record["effective_date"])
    require(start <= first < end and record["valid_until"] == end.isoformat()
            and record["anchor"] == start.isoformat(), f"STABLE_{surface}_ROLLING_WINDOW")
    stop = path(root, day, "stop")
    require(not stop.is_symlink(), f"STABLE_{surface}_ROLLING_STOP_PATH")
    if stop.exists():
        value = json.loads(stop.read_bytes())
        at = _instant(value["stopped_at"])
        until = dt.date.fromisoformat(value["stop_from"])
        require(value["active_sha"] == record["active_sha"] and (at <= now or day < until)
                and value["stop_sha"] == digest({k: v for k, v in value.items() if k != "stop_sha"})
                and at.astimezone(JST).date() < until <= end, f"STABLE_{surface}_ROLLING_STOP")
        if day >= until:
            return None
    return record if day >= first else None


def turf_podium_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / TURF_PODIUM_MODEL / start.isoformat() / (kind + ".json")


def turf_podium_for(root, day, *, now):
    return _rolling_for(root, day, turf_podium_path, TURF_PODIUM_MODEL, "TURF_PODIUM", now)


def dirt_exact_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / DIRT_EXACT_MODEL / start.isoformat() / (kind + ".json")


def dirt_exact_for(root, day, *, now):
    return _rolling_for(root, day, dirt_exact_path, DIRT_EXACT_MODEL, "DIRT_EXACT", now)


def outcome_stage_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / OUTCOME_STAGE_MODEL / start.isoformat() / (kind + ".json")


def outcome_stage_for(root, day, *, now):
    return _rolling_for(root, day, outcome_stage_path, OUTCOME_STAGE_MODEL, "OUTCOME_STAGE", now)


def place_stage_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / PLACE_STAGE_MODEL / start.isoformat() / (kind + ".json")


def place_stage_for(root, day, *, now):
    return _rolling_for(root, day, place_stage_path, PLACE_STAGE_MODEL, "PLACE_STAGE", now)


def text_stage_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / TEXT_STAGE_MODEL / start.isoformat() / (kind + ".json")


def text_stage_for(root, day, *, now):
    return _rolling_for(root, day, text_stage_path, TEXT_STAGE_MODEL, "TEXT_STAGE", now)


def carry_stage_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / CARRY_STAGE_MODEL / start.isoformat() / (kind + ".json")


def carry_stage_for(root, day, *, now):
    return _rolling_for(root, day, carry_stage_path, CARRY_STAGE_MODEL, "CARRY_STAGE", now)


def run_pool_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / RUN_POOL_MODEL / start.isoformat() / (kind + ".json")


def run_pool_for(root, day, *, now):
    return _rolling_for(root, day, run_pool_path, RUN_POOL_MODEL, "RUN_POOL", now)


def run_reading_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / RUN_READING_MODEL / start.isoformat() / (kind + ".json")


def run_reading_for(root, day, *, now):
    return _rolling_for(root, day, run_reading_path, RUN_READING_MODEL, "RUN_READING", now)


def run_years_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / RUN_YEARS_MODEL / start.isoformat() / (kind + ".json")


def run_years_for(root, day, *, now):
    return _rolling_for(root, day, run_years_path, RUN_YEARS_MODEL, "RUN_YEARS", now)


def ability_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / ABILITY_MODEL / start.isoformat() / (kind + ".json")


def ability_for(root, day, *, now):
    return _rolling_for(root, day, ability_path, ABILITY_MODEL, "ABILITY", now)


def people_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / PEOPLE_MODEL / start.isoformat() / (kind + ".json")


def people_for(root, day, *, now):
    return _rolling_for(root, day, people_path, PEOPLE_MODEL, "PEOPLE", now)


def old_mix_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / OLD_MIX_MODEL / start.isoformat() / (kind + ".json")


def old_mix_for(root, day, *, now):
    return _rolling_for(root, day, old_mix_path, OLD_MIX_MODEL, "OLD_MIX", now)


def race_net_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / RACE_NET_MODEL / start.isoformat() / (kind + ".json")


def race_net_for(root, day, *, now):
    return _rolling_for(root, day, race_net_path, RACE_NET_MODEL, "RACE_NET", now)


def release_for(root: Path, day: dt.date, *, now, post=None):
    parent = race_net_parent_for(root, day, now=now, post=post)
    netted = race_net_for(root, day, now=now)
    if netted is None:
        return parent
    require(parent is not None and parent["model_version"] == netted["parent_model"] == OLD_MIX_MODEL
            and parent["release_sha"] == netted["parent_release_sha"]
            and parent["base_release_sha"] == netted["base_release_sha"]
            and parent["valid_until"] == netted["valid_until"],
            "STABLE_RACE_NET_PARENT_CHANGED")
    return netted


def race_net_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = old_mix_parent_for(root, day, now=now, post=post)
    mixed = old_mix_for(root, day, now=now)
    if mixed is None:
        return parent
    require(parent is not None and parent["model_version"] == mixed["parent_model"] == PEOPLE_MODEL
            and parent["release_sha"] == mixed["parent_release_sha"]
            and parent["base_release_sha"] == mixed["base_release_sha"]
            and parent["valid_until"] == mixed["valid_until"],
            "STABLE_OLD_MIX_PARENT_CHANGED")
    return mixed


def old_mix_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = people_parent_for(root, day, now=now, post=post)
    apart = people_for(root, day, now=now)
    if apart is None:
        return parent
    require(parent is not None and parent["model_version"] == apart["parent_model"] == ABILITY_MODEL
            and parent["release_sha"] == apart["parent_release_sha"]
            and parent["base_release_sha"] == apart["base_release_sha"]
            and parent["valid_until"] == apart["valid_until"],
            "STABLE_PEOPLE_PARENT_CHANGED")
    return apart


def people_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = ability_parent_for(root, day, now=now, post=post)
    solved = ability_for(root, day, now=now)
    if solved is None:
        return parent
    require(parent is not None and parent["model_version"] == solved["parent_model"] == RUN_YEARS_MODEL
            and parent["release_sha"] == solved["parent_release_sha"]
            and parent["base_release_sha"] == solved["base_release_sha"]
            and parent["valid_until"] == solved["valid_until"],
            "STABLE_ABILITY_PARENT_CHANGED")
    return solved


def ability_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = run_years_parent_for(root, day, now=now, post=post)
    longer = run_years_for(root, day, now=now)
    if longer is None:
        return parent
    require(parent is not None and parent["model_version"] == longer["parent_model"] == RUN_READING_MODEL
            and parent["release_sha"] == longer["parent_release_sha"]
            and parent["base_release_sha"] == longer["base_release_sha"]
            and parent["valid_until"] == longer["valid_until"],
            "STABLE_RUN_YEARS_PARENT_CHANGED")
    return longer


def run_years_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = run_reading_parent_for(root, day, now=now, post=post)
    reading = run_reading_for(root, day, now=now)
    if reading is None:
        return parent
    require(parent is not None and parent["model_version"] == reading["parent_model"] == RUN_POOL_MODEL
            and parent["release_sha"] == reading["parent_release_sha"]
            and parent["base_release_sha"] == reading["base_release_sha"]
            and parent["valid_until"] == reading["valid_until"],
            "STABLE_RUN_READING_PARENT_CHANGED")
    return reading


def run_reading_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = run_pool_parent_for(root, day, now=now, post=post)
    pooled = run_pool_for(root, day, now=now)
    if pooled is None:
        return parent
    require(parent is not None and parent["model_version"] == pooled["parent_model"] == CARRY_STAGE_MODEL
            and parent["release_sha"] == pooled["parent_release_sha"]
            and parent["base_release_sha"] == pooled["base_release_sha"]
            and parent["valid_until"] == pooled["valid_until"],
            "STABLE_RUN_POOL_PARENT_CHANGED")
    return pooled


def run_pool_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = carry_stage_parent_for(root, day, now=now, post=post)
    carried = carry_stage_for(root, day, now=now)
    if carried is None:
        return parent
    require(parent is not None and parent["model_version"] == carried["parent_model"] == TEXT_STAGE_MODEL
            and parent["release_sha"] == carried["parent_release_sha"]
            and parent["base_release_sha"] == carried["base_release_sha"]
            and parent["valid_until"] == carried["valid_until"],
            "STABLE_CARRY_STAGE_PARENT_CHANGED")
    return carried


def carry_stage_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = text_stage_parent_for(root, day, now=now, post=post)
    comments = text_stage_for(root, day, now=now)
    if comments is None:
        return parent
    require(parent is not None and parent["model_version"] == comments["parent_model"] == PLACE_STAGE_MODEL
            and parent["release_sha"] == comments["parent_release_sha"]
            and parent["base_release_sha"] == comments["base_release_sha"]
            and parent["valid_until"] == comments["valid_until"],
            "STABLE_TEXT_STAGE_PARENT_CHANGED")
    return comments


def text_stage_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = place_stage_parent_for(root, day, now=now, post=post)
    place = place_stage_for(root, day, now=now)
    if place is None:
        return parent
    require(parent is not None and parent["model_version"] == place["parent_model"] == OUTCOME_STAGE_MODEL
            and parent["release_sha"] == place["parent_release_sha"]
            and parent["base_release_sha"] == place["base_release_sha"]
            and parent["valid_until"] == place["valid_until"],
            "STABLE_PLACE_STAGE_PARENT_CHANGED")
    return place


def place_stage_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = outcome_stage_parent_for(root, day, now=now, post=post)
    stage = outcome_stage_for(root, day, now=now)
    if stage is None:
        return parent
    require(parent is not None and parent["model_version"] == stage["parent_model"] == DIRT_EXACT_MODEL
            and parent["release_sha"] == stage["parent_release_sha"]
            and parent["base_release_sha"] == stage["base_release_sha"]
            and parent["valid_until"] == stage["valid_until"],
            "STABLE_OUTCOME_STAGE_PARENT_CHANGED")
    return stage


def outcome_stage_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = dirt_exact_parent_for(root, day, now=now, post=post)
    exact = dirt_exact_for(root, day, now=now)
    if exact is None:
        return parent
    require(parent is not None and parent["model_version"] == exact["parent_model"] == DIRT_PODIUM_MODEL
            and parent["release_sha"] == exact["parent_release_sha"]
            and parent["base_release_sha"] == exact["base_release_sha"]
            and parent["valid_until"] == exact["valid_until"],
            "STABLE_DIRT_EXACT_PARENT_CHANGED")
    return exact


def dirt_podium_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / DIRT_PODIUM_MODEL / start.isoformat() / (kind + ".json")


def dirt_podium_for(root, day, *, now):
    return _rolling_for(root, day, dirt_podium_path, DIRT_PODIUM_MODEL, "DIRT_PODIUM", now)


def dirt_exact_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = dirt_podium_parent_for(root, day, now=now, post=post)
    podium = dirt_podium_for(root, day, now=now)
    if podium is None:
        return parent
    require(parent is not None and parent["model_version"] == podium["parent_model"] == TURF_PODIUM_MODEL
            and parent["release_sha"] == podium["parent_release_sha"]
            and parent["base_release_sha"] == podium["base_release_sha"]
            and parent["valid_until"] == podium["valid_until"],
            "STABLE_DIRT_PODIUM_PARENT_CHANGED")
    return podium


def dirt_podium_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = turf_podium_parent_for(root, day, now=now, post=post)
    podium = turf_podium_for(root, day, now=now)
    if podium is None:
        return parent
    require(parent is not None and parent["model_version"] == podium["parent_model"] == DIRT_ROLLING_MODEL
            and parent["release_sha"] == podium["parent_release_sha"]
            and parent["base_release_sha"] == podium["base_release_sha"]
            and parent["valid_until"] == podium["valid_until"],
            "STABLE_TURF_PODIUM_PARENT_CHANGED")
    return podium


def turf_podium_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = dirt_parent_for(root, day, now=now, post=post)
    rolling = dirt_rolling_for(root, day, now=now)
    if rolling is None:
        return parent
    require(parent is not None and parent["model_version"] == rolling["parent_model"] == TURF_ROLLING_MODEL
            and parent["release_sha"] == rolling["parent_release_sha"]
            and parent["base_release_sha"] == rolling["base_release_sha"],
            "STABLE_DIRT_ROLLING_PARENT_CHANGED")
    return rolling


def dirt_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = flat_parent_for(root, day, now=now, post=post)
    rolling = turf_rolling_for(root, day, now=now)
    if rolling is None:
        return parent
    require(parent is not None and parent["model_version"] == rolling["parent_model"]
            and parent["release_sha"] == rolling["parent_release_sha"]
            and parent["base_release_sha"] == rolling["base_release_sha"],
            "STABLE_TURF_ROLLING_PARENT_CHANGED")
    return rolling


def flat_extended_path(root, day, kind):
    start, _ = turf_rolling_window(day)
    return artifact_root(root) / "releases" / FLAT_EXTENDED_MODEL / start.isoformat() / (kind + ".json")


def flat_extended_for(root, day, *, now):
    return _rolling_for(root, day, flat_extended_path, FLAT_EXTENDED_MODEL, "FLAT_EXTENDED", now)


def flat_parent_for(root: Path, day: dt.date, *, now, post=None):
    parent = flat_dated_parent_for(root, day, now=now, post=post)
    extended = flat_extended_for(root, day, now=now)
    if extended is None:
        return parent
    require(parent is not None and parent["model_version"] == extended["parent_model"] == TURF_CLOCK_PROFILE_MODEL
            and parent["release_sha"] == extended["parent_release_sha"]
            and parent["base_release_sha"] == extended["base_release_sha"],
            "STABLE_FLAT_EXTENDED_PARENT_CHANGED")
    return extended


def flat_dated_parent_for(root: Path, day: dt.date, *, now, post=None):
    """Resolve the model used by both the API and new time-slot decisions."""
    base = active_release(root, now=now)
    turf = turf_activation(root, now=now)
    surface = surface_activation(root, now=now)
    distance = distance_activation(root, now=now)
    season = season_activation(root, now=now)
    identity = turf_identity_activation(root, now=now)
    draw = dirt_draw_activation(root, now=now)
    pace = dirt_pace_activation(root, now=now)
    clock = turf_clock_activation(root, now=now)
    opponent = dirt_opponent_activation(root, now=now)
    opponent_weight = dirt_opponent_weight_activation(root, now=now)
    recent_teacher = flat_recent_teacher_activation(root, now=now)
    turf_amplified = turf_matchup_amplified_activation(root, now=now)
    turf_connection = turf_connection_activation(root, now=now)
    turf_clock_profile = turf_clock_profile_activation(root, now=now)
    flat_annual = flat_annual_activation(root, now=now)
    flat_peer = flat_peer_activation(root, now=now)
    flat_connection = flat_connection_activation(root, now=now)
    flat_connection_history = flat_connection_history_activation(root, now=now)
    flat_ukc_age = flat_ukc_age_activation(root, now=now)
    turn_specialist = flat_turn_specialist_activation(root, now=now)
    exposure_specialist = _surface_activation(
        flat_exposure_specialist_activation_path(root), FLAT_EXPOSURE_SPECIALIST_MODEL, now=now,
    )
    use_flat_annual = flat_annual is not None and (
        dt.date.fromisoformat(flat_annual["effective_date"])
        <= day
        < dt.date.fromisoformat(flat_annual["valid_until"])
    )
    use_flat_peer = flat_peer is not None and (
        dt.date.fromisoformat(flat_peer["effective_date"])
        <= day
        < dt.date.fromisoformat(flat_peer["valid_until"])
    )
    use_flat_connection = flat_connection is not None and (
        dt.date.fromisoformat(flat_connection["effective_date"])
        <= day
        < dt.date.fromisoformat(flat_connection["valid_until"])
    )
    use_flat_connection_history = flat_connection_history is not None and (
        dt.date.fromisoformat(flat_connection_history["effective_date"])
        <= day
        < dt.date.fromisoformat(flat_connection_history["valid_until"])
    )
    use_flat_ukc_age = flat_ukc_age is not None and (
        dt.date.fromisoformat(flat_ukc_age["effective_date"])
        <= day
        < dt.date.fromisoformat(flat_ukc_age["valid_until"])
    )
    use_turn_specialist = turn_specialist is not None and (
        dt.date.fromisoformat(turn_specialist["effective_date"])
        <= day
        < dt.date.fromisoformat(turn_specialist["valid_until"])
    )
    use_exposure_specialist = exposure_specialist is not None and (
        dt.date.fromisoformat(exposure_specialist["effective_date"])
        <= day
        < dt.date.fromisoformat(exposure_specialist["valid_until"])
    )
    use_distance = distance is not None and day >= dt.date.fromisoformat(distance["effective_date"])
    use_season = season is not None and day >= dt.date.fromisoformat(season["effective_date"])
    use_identity = identity is not None and day >= dt.date.fromisoformat(identity["effective_date"])
    use_draw = draw is not None and day >= dt.date.fromisoformat(draw["effective_date"])
    use_pace = pace is not None and day >= dt.date.fromisoformat(pace["effective_date"])
    use_clock = clock is not None and day >= dt.date.fromisoformat(clock["effective_date"])
    use_opponent = opponent is not None and day >= dt.date.fromisoformat(opponent["effective_date"])
    use_opponent_weight = opponent_weight is not None and day >= dt.date.fromisoformat(opponent_weight["effective_date"])
    use_recent_teacher = recent_teacher is not None and day >= dt.date.fromisoformat(recent_teacher["effective_date"])
    use_turf_amplified = turf_amplified is not None and day >= dt.date.fromisoformat(turf_amplified["effective_date"])
    use_turf_connection = turf_connection is not None and day >= dt.date.fromisoformat(turf_connection["effective_date"])
    use_turf_clock_profile = turf_clock_profile is not None and day >= dt.date.fromisoformat(turf_clock_profile["effective_date"])
    if use_draw:
        require(
            use_identity and draw["turf_identity_release_sha"] == identity["release_sha"]
            and draw["base_release_sha"] == identity["base_release_sha"],
            "STABLE_DIRT_DRAW_PARENT_RELEASE_CHANGED",
        )
    if use_pace:
        require(use_draw and pace["dirt_draw_release_sha"] == draw["release_sha"]
                and pace["base_release_sha"] == draw["base_release_sha"],
                "STABLE_DIRT_PACE_PARENT_RELEASE_CHANGED")
    if use_clock:
        require(use_pace and clock["dirt_pace_release_sha"] == pace["release_sha"]
                and clock["base_release_sha"] == pace["base_release_sha"],
                "STABLE_TURF_CLOCK_PARENT_RELEASE_CHANGED")
    if use_opponent:
        require(use_clock and opponent["turf_clock_release_sha"] == clock["release_sha"]
                and opponent["base_release_sha"] == clock["base_release_sha"],
                "STABLE_DIRT_OPPONENT_PARENT_RELEASE_CHANGED")
    if use_opponent_weight:
        require(use_opponent and opponent_weight["dirt_opponent_release_sha"] == opponent["release_sha"]
                and opponent_weight["base_release_sha"] == opponent["base_release_sha"],
                "STABLE_DIRT_OPPONENT_WEIGHT_PARENT_RELEASE_CHANGED")
    if use_recent_teacher:
        require(use_opponent_weight and recent_teacher["dirt_opponent_weight_release_sha"] == opponent_weight["release_sha"]
                and recent_teacher["base_release_sha"] == opponent_weight["base_release_sha"],
                "STABLE_FLAT_RECENT_TEACHER_PARENT_RELEASE_CHANGED")
    if use_turf_amplified:
        require(use_recent_teacher and turf_amplified["flat_recent_teacher_release_sha"] == recent_teacher["release_sha"]
                and turf_amplified["base_release_sha"] == recent_teacher["base_release_sha"],
                "STABLE_TURF_MATCHUP_AMPLIFIED_PARENT_RELEASE_CHANGED")
    if use_turf_connection:
        require(use_turf_amplified and turf_connection["turf_matchup_amplified_release_sha"] == turf_amplified["release_sha"]
                and turf_connection["base_release_sha"] == turf_amplified["base_release_sha"],
                "STABLE_TURF_CONNECTION_PARENT_RELEASE_CHANGED")
    if use_turf_clock_profile:
        require(use_turf_connection and turf_clock_profile["turf_connection_release_sha"] == turf_connection["release_sha"]
                and turf_clock_profile["base_release_sha"] == turf_connection["base_release_sha"],
                "STABLE_TURF_CLOCK_PROFILE_PARENT_RELEASE_CHANGED")
    if use_flat_annual:
        require(
            use_turf_clock_profile
            and flat_annual["turf_clock_profile_release_sha"] == turf_clock_profile["release_sha"]
            and flat_annual["base_release_sha"] == turf_clock_profile["base_release_sha"],
            "STABLE_FLAT_ANNUAL_PARENT_RELEASE_CHANGED",
        )
    if use_flat_peer:
        require(
            use_flat_annual
            and flat_peer["flat_annual_release_sha"] == flat_annual["release_sha"]
            and flat_peer["base_release_sha"] == flat_annual["base_release_sha"],
            "STABLE_FLAT_PEER_PARENT_RELEASE_CHANGED",
        )
    if use_flat_connection:
        require(
            use_flat_peer
            and flat_connection["flat_peer_release_sha"] == flat_peer["release_sha"]
            and flat_connection["base_release_sha"] == flat_peer["base_release_sha"],
            "STABLE_FLAT_CONNECTION_PARENT_RELEASE_CHANGED",
        )
    if use_flat_connection_history:
        require(
            use_flat_connection
            and flat_connection_history["flat_connection_release_sha"] == flat_connection["release_sha"]
            and flat_connection_history["base_release_sha"] == flat_connection["base_release_sha"],
            "STABLE_FLAT_CONNECTION_HISTORY_PARENT_RELEASE_CHANGED",
        )
    if use_flat_ukc_age:
        require(
            use_flat_connection_history
            and flat_ukc_age["flat_connection_history_release_sha"] == flat_connection_history["release_sha"]
            and flat_ukc_age["base_release_sha"] == flat_connection_history["base_release_sha"],
            "STABLE_FLAT_UKC_AGE_PARENT_RELEASE_CHANGED",
        )
    if use_turn_specialist:
        require(
            use_flat_ukc_age
            and turn_specialist["flat_ukc_age_release_sha"] == flat_ukc_age["release_sha"]
            and turn_specialist["base_release_sha"] == flat_ukc_age["base_release_sha"],
            "STABLE_FLAT_TURN_SPECIALIST_PARENT_RELEASE_CHANGED",
        )
    if use_exposure_specialist:
        require(
            use_turn_specialist
            and exposure_specialist["flat_turn_specialist_release_sha"] == turn_specialist["release_sha"]
            and exposure_specialist["base_release_sha"] == turn_specialist["base_release_sha"],
            "STABLE_FLAT_EXPOSURE_SPECIALIST_PARENT_RELEASE_CHANGED",
        )
    if use_identity:
        require(
            use_season
            and identity["season_release_sha"] == season["release_sha"]
            and identity["base_release_sha"] == season["base_release_sha"],
            "STABLE_TURF_IDENTITY_PARENT_RELEASE_CHANGED",
        )
    if use_season:
        require(
            use_distance
            and season["distance_release_sha"] == distance["release_sha"]
            and season["base_release_sha"] == distance["base_release_sha"],
            "STABLE_SEASON_PARENT_RELEASE_CHANGED",
        )
    if use_distance:
        require(
            surface is not None
            and surface["release_sha"] == distance["surface_release_sha"]
            and surface["base_release_sha"] == distance["base_release_sha"]
            and day >= dt.date.fromisoformat(surface["effective_date"]),
            "STABLE_DISTANCE_PARENT_RELEASE_CHANGED",
        )
    if surface is not None and day >= dt.date.fromisoformat(surface["effective_date"]):
        require(
            base is not None and base["release_sha"] == surface["base_release_sha"]
            and turf is not None and turf["release_sha"] == surface["turf_release_sha"]
            and day >= dt.date.fromisoformat(turf["effective_date"]),
            "STABLE_SURFACE_PARENT_RELEASE_CHANGED",
        )
        if use_identity:
            if use_opponent:
                if use_recent_teacher:
                    if use_turf_amplified:
                        if use_turf_connection:
                            if use_exposure_specialist:
                                return exposure_specialist
                            if use_turn_specialist:
                                return turn_specialist
                            if use_flat_ukc_age:
                                return flat_ukc_age
                            if use_flat_connection_history:
                                return flat_connection_history
                            if use_flat_connection:
                                return flat_connection
                            if use_flat_peer:
                                return flat_peer
                            if use_flat_annual:
                                return flat_annual
                            return turf_clock_profile if use_turf_clock_profile else turf_connection
                        return turf_amplified
                    return recent_teacher
                return opponent_weight if use_opponent_weight else opponent
            if use_pace:
                return clock if use_clock else pace
            return draw if use_draw else identity
        if use_season:
            return season
        return distance if use_distance else surface
    if turf is not None and day >= dt.date.fromisoformat(turf["effective_date"]):
        require(base is not None and base["release_sha"] == turf["base_release_sha"],
                "STABLE_TURF_BASE_RELEASE_CHANGED")
        return turf
    if base is not None:
        at = _instant(base["activated_at"])
        if day >= at.astimezone(JST).date() and (post is None or post > at):
            return base
    return None


def validate_forecast(value, day, race_id, *, now):
    require(
        value["schema_version"] == SCHEMA
        and (value["model_version"] == MODEL or value["model_version"] in VERSIONED_MODELS)
        and SHA.fullmatch(value["release_sha"])
        and SHA.fullmatch(value["input_sha"])
        and value["race_date"] == day.isoformat()
        and value["race_id"] == race_id
        and value["forecast_sha"]
        == digest({k: v for k, v in value.items() if k != "forecast_sha"}),
        "STABLE_FORECAST_INVALID",
    )
    if value["model_version"] in OBSTACLE_MODELS:
        require(type(value.get("track_code")) is int and value["track_code"] == OBSTACLE_TRACK_CODE,
                "STABLE_OBSTACLE_FORECAST_TRACK_INVALID")
    cutoff, computed, post = map(
        _instant, (value["input_as_of"], value["computed_at"], value["post_at"])
    )
    require(
        cutoff.astimezone(JST).date() == day == post.astimezone(JST).date()
        and cutoff.astimezone(JST).time() <= dt.time(9)
        and cutoff <= computed <= now and computed < post,
        "STABLE_TIME_INVALID",
    )
    rows = value["horses"]
    require(isinstance(rows, list) and 3 <= len(rows) <= 18, "STABLE_FIELD_INVALID")
    declared = value["declared_count"]
    depth = value["place_depth"]
    require(
        type(declared) is int and len(rows) <= declared <= 18
        and depth == (3 if len(rows) >= 8 else None),
        "STABLE_PLACE_DEPTH_INVALID",
    )
    ids, numbers = set(), set()
    totals = [0.0] * len(PROBABILITIES)
    for row in rows:
        horse_id, number = row["horse_id"], row["horse_number"]
        require(
            HORSE_ID.fullmatch(horse_id) and horse_id not in ids
            and type(number) is int and 1 <= number <= 18 and number not in numbers,
            "STABLE_FIELD_INVALID",
        )
        probabilities = [row[k] for k in PROBABILITIES]
        require(
            all(type(p) in {int, float} and math.isfinite(p) for p in probabilities)
            and 0 <= probabilities[0] <= probabilities[1] <= probabilities[2] <= 1,
            "STABLE_PROBABILITY_INVALID",
        )
        totals = [total + p for total, p in zip(totals, probabilities, strict=True)]
        ids.add(horse_id)
        numbers.add(number)
    require(
        all(math.isclose(v, n, rel_tol=0, abs_tol=1e-8) for n, v in enumerate(totals, 1)),
        "STABLE_PROBABILITY_MASS_INVALID",
    )
    return value


def read_forecast(path, day, race_id, *, now):
    path = Path(path)
    require(not any(p.is_symlink() for p in (path, *path.parents)), "STABLE_FORECAST_PATH_INVALID")
    require(path.stat().st_size <= 48_000, "STABLE_FORECAST_INVALID")
    return validate_forecast(json.loads(path.read_bytes()), day, race_id, now=now)
