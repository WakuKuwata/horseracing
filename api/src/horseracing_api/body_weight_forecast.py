"""The forecast remade with the published body weights (v37, specs/235), for display.

Read only. It is used only when it was made from exactly the morning forecast the slot record
used; otherwise, and on any doubt about the file, the slot's own (morning) values stay. The
purchase candidates and the slot records never change.
"""

import datetime as dt
import json
import math

from horseracing_eval import stable_forecast as saved

MODEL = "jrdb-stable-pl-flat-body-weight-v37"
SCHEMA = "stable-weight-forecast-v1"


def home(root):
    return root / "artifacts/source-exclusive180/stable-forecast-weight"


def _sealed(path, key):
    saved.require(
        not any(p.is_symlink() for p in (path, *path.parents)) and path.stat().st_size <= 128_000,
        "BODY_WEIGHT_FILE",
    )
    value = json.loads(path.read_bytes())
    saved.require(
        value[key] == saved.digest({k: v for k, v in value.items() if k != key}), "BODY_WEIGHT_SEAL"
    )
    return value


def _release(root, day):
    """The release that serves `day`: the newest activated half, unless stopped by then."""
    for path in sorted((home(root) / "releases").glob("*/active.json"), reverse=True):
        active = _sealed(path, "active_sha")
        if not active["effective_date"] <= day.isoformat() < active["valid_until"]:
            continue
        stop = path.with_name("stop.json")
        return (
            None
            if stop.exists() and _sealed(stop, "stop_sha")["stop_from"] <= day.isoformat()
            else active["release_sha"]
        )
    return None


def read(root, race, receipt, *, now):
    """The verified v37 forecast behind the same morning forecast as `receipt`, or None."""
    try:
        release = _release(root, race.race_date)
        path = home(root) / race.race_date.isoformat() / f"{race.race_id}.json"
        if release is None or not path.exists():
            return None
        value = _sealed(path, "forecast_sha")
        computed, post = (dt.datetime.fromisoformat(value[k]) for k in ("computed_at", "post_at"))
        horses = value["horses"]
        saved.require(
            value["schema"] == SCHEMA
            and value["model_version"] == MODEL
            and value["release_sha"] == release
            and value["race_id"] == race.race_id
            and value["race_date"] == race.race_date.isoformat()
            and value["parent_model"] == receipt["model_version"]
            and value["parent_forecast_sha"] == receipt["forecast_sha"]
            and value["target_market_prices_used"] is False
            and dt.datetime.fromisoformat(value["weights_observed_at"]) <= computed <= now
            and computed < post == race.post_time
            and sorted((h["horse_id"], h["horse_number"]) for h in horses)
            == sorted((r["horse_id"], r["horse_number"]) for r in receipt["rows"])
            and all(
                0 <= h["win_probability"] <= h["top2_probability"] <= h["top3_probability"] <= 1
                for h in horses
            )
            and all(
                math.isclose(sum(h[k] for h in horses), n, abs_tol=1e-8)
                for n, k in enumerate(saved.PROBABILITIES, 1)
            ),
            "BODY_WEIGHT_FORECAST_INVALID",
        )
        return value
    except (OSError, KeyError, TypeError, ValueError):
        return None


def overlay(root, race, receipt, *, now):
    """`receipt` with v37's probabilities and expected returns, and when the weights were read."""
    value = read(root, race, receipt, now=now)
    if value is None:
        return receipt, None
    own = {h["horse_id"]: h for h in value["horses"]}
    rows = [
        {
            **r,
            **{k: own[r["horse_id"]][k] for k in saved.PROBABILITIES},
            "win_expected_return": own[r["horse_id"]]["win_probability"] * r["official_win_odds"],
        }
        for r in receipt["rows"]
    ]
    decided = max(receipt["decided_at"], value["computed_at"], key=dt.datetime.fromisoformat)
    return {**receipt, "rows": rows, "model_version": MODEL, "decided_at": decided}, value[
        "weights_observed_at"
    ]
