"""Dated releases must preserve historical decisions and not leak into the next half."""

import datetime as dt
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.turf_rolling import deploy, train, runtime

DAY = dt.date(2026, 12, 22)
NOW = dt.datetime(2026, 12, 21, 8, tzinfo=s.JST)
PARENT = dict(
    model_version=s.FLAT_EXPOSURE_SPECIALIST_MODEL,
    base_release_sha="f" * 64,
    release_sha="b" * 64,
)


def signed():
    return c.seal(
        dict(
            model=s.TURF_ROLLING_MODEL,
            parent_model=PARENT["model_version"],
            base_release_sha=PARENT["base_release_sha"],
            parent_release_sha=PARENT["release_sha"],
            anchor="2026-07-01",
            valid_until="2027-01-01",
        ),
        "release_sha",
    )


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "artifact_root", lambda root: tmp_path.resolve())
    monkeypatch.setattr(s, "flat_parent_for", lambda *a, **k: PARENT.copy())
    marker = deploy.marker(signed(), DAY, NOW)
    c.write(s.turf_rolling_path(tmp_path, DAY, "active"), marker)
    return tmp_path, marker


@pytest.mark.parametrize(
    "stamp,expected",
    [
        ("2026-07-01", ("2023-07-01", "2026-06-23", "2027-01-01")),
        ("2027-01-01", ("2024-01-01", "2026-12-24", "2027-07-01")),
        ("2027-07-01", ("2024-07-01", "2027-06-23", "2028-01-01")),
    ],
)
def test_windows(stamp, expected):
    anchor = dt.date.fromisoformat(stamp)
    assert tuple(d.isoformat() for d in train.period(anchor)) == expected
    assert s.turf_rolling_window(anchor) == (
        anchor,
        dt.date.fromisoformat(expected[-1]),
    )


def test_rejects_backdating_and_non_anchor():
    with pytest.raises(ValueError):
        train.period(DAY)
    with pytest.raises(ValueError):
        deploy.marker(signed(), NOW.date(), NOW)


def test_route_date_stop_and_replay(isolated):
    root, active = isolated
    old = DAY - dt.timedelta(days=2)
    assert s.release_for(root, old, now=NOW - dt.timedelta(days=1)) == PARENT
    assert s.release_for(root, DAY, now=NOW) == active
    assert s.release_for(root, dt.date(2026, 12, 31), now=NOW) == active
    assert s.release_for(root, dt.date(2027, 1, 1), now=NOW) == PARENT
    stop = dt.date(2026, 12, 27)
    value = c.seal(
        dict(
            stopped_at=NOW.isoformat(),
            active_sha=active["active_sha"],
            stop_from=stop.isoformat(),
        ),
        "stop_sha",
    )
    path = s.turf_rolling_path(root, DAY, "stop")
    c.write(path, value)
    assert s.release_for(root, DAY, now=NOW) == active
    assert s.release_for(root, stop, now=NOW) == PARENT
    c.write(path, {**value, "stop_from": "2026-12-26"})
    with pytest.raises(ValueError, match="STABLE_TURF_ROLLING_STOP"):
        s.release_for(root, stop, now=NOW)


def test_refuses_wrong_parent_and_changed_marker(isolated):
    root, active = isolated
    with (
        patch.dict(PARENT, release_sha="c" * 64),
        pytest.raises(ValueError, match="PARENT_CHANGED"),
    ):
        s.release_for(root, DAY, now=NOW)
    c.write(
        s.turf_rolling_path(root, DAY, "active"), {**active, "release_sha": "a" * 64}
    )
    with pytest.raises(ValueError, match="ACTIVE_INVALID"):
        s.release_for(root, DAY, now=NOW)


def test_runtime_rejects_incomplete_or_mutated_fit(tmp_path):
    folder = tmp_path.resolve()
    ledger = pd.DataFrame(
        dict(race_date=["2026-06-21"], race_id=["r"], horse_number=[1], track_code=[1])
    )
    ledger.to_parquet(folder / "ledger.parquet")
    fit = c.seal(
        dict(
            anchor="2026-07-01",
            train_from="2023-07-01",
            cutoff="2026-06-23",
            valid_until="2027-01-01",
            folds={
                "2026-07-01": dict(
                    first="2026-06-21", last="2026-06-21", rows=1, races=1
                )
            },
            recipe="all_3",
            target_market_prices_used=False,
            ledger_sha=c.file_sha(folder / "ledger.parquet"),
            coefficients={k: np.zeros(v).tolist() for k, v in runtime.SHAPES.items()},
        ),
        "fit_sha",
    )

    def prepare(f):
        manifest = c.seal(
            dict(
                **signed(),
                runtime_sha=c.file_sha(runtime.__file__),
                fit_sha=f["fit_sha"],
            ),
            "release_sha",
        )
        c.write(folder / "manifest.json", manifest)
        c.write(folder / "fit.json", f)
        return deploy.marker(manifest, DAY, NOW)

    active = prepare(fit)
    assert runtime.load(folder, active, DAY)[0] == fit
    for delta in [
        dict(target_market_prices_used=True),
        dict(cutoff="2026-06-30"),
        dict(coefficients={}),
    ]:
        altered = prepare(c.seal({**fit, **delta}, "fit_sha"))
        with pytest.raises(ValueError, match="TURF_ROLLING"):
            runtime.load(folder, altered, DAY)
    active = prepare(fit)
    (folder / "ledger.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="BINDING"):
        runtime.load(folder, active, DAY)
