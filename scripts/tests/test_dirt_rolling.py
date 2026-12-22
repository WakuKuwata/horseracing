"""Guard the history boundary, version selection, and age-gated production path."""

import datetime as dt
import numpy as np
import pandas as pd
import pytest

from scripts.dirt_rolling import model as m, runtime, deploy
from horseracing_eval import stable_forecast as s
from scripts.jrdb_morning184 import common as c

DAY = dt.date(2026, 12, 26)
NOW = dt.datetime(2026, 12, 21, 11, tzinfo=s.JST)


def test_route(tmp_path, monkeypatch):
    with deploy.wiring():
        parent = dict(
            model_version=s.TURF_ROLLING_MODEL,
            release_sha="f" * 64,
            base_release_sha="b" * 64,
        )
        monkeypatch.setattr(s, "artifact_root", lambda root: tmp_path.resolve())
        monkeypatch.setattr(s, "dirt_parent_for", lambda *a, **k: parent.copy())
        record = c.seal(
            dict(
                model=s.DIRT_ROLLING_MODEL,
                parent_model=s.TURF_ROLLING_MODEL,
                parent_release_sha=parent["release_sha"],
                base_release_sha=parent["base_release_sha"],
                anchor="2026-07-01",
                valid_until="2027-01-01",
            ),
            "release_sha",
        )
        active = deploy.marker(record, DAY, NOW)
        c.write(s.dirt_rolling_path(tmp_path, DAY, "active"), active)
        assert s.release_for(tmp_path, DAY, now=NOW) == active
        for date in [DAY - dt.timedelta(days=1), dt.date(2027, 1, 1)]:
            assert s.release_for(tmp_path, date, now=NOW) == parent
        parent["release_sha"] = "a" * 64
        with pytest.raises(ValueError, match="PARENT_CHANGED"):
            s.release_for(tmp_path, DAY, now=NOW)
        c.write(
            s.dirt_rolling_path(tmp_path, DAY, "stop"),
            c.seal(
                dict(
                    active_sha=active["active_sha"],
                    stopped_at=NOW.isoformat(),
                    stop_from=str(DAY),
                ),
                "stop_sha",
            ),
        )
        assert s.release_for(tmp_path, DAY, now=NOW) == parent


def sample(date):
    return pd.DataFrame(
        dict(
            race_id="r",
            race_date=date,
            horse_id=list("abcdefgh"),
            horse_number=range(1, 9),
            track_code=2,
            field_size=8,
            idm=42.0,
            finish_order=range(1, 9),
            new_win=0.125,
            new_top2=0.25,
            new_place=0.375,
            win=[True] + [False] * 7,
            top2=[True] * 2 + [False] * 6,
            place=[True] * 3 + [False] * 5,
        )
    )


def test_pending_needs_formal_outcomes_and_seven_days():
    history = sample("2026-12-12")
    z = sample("2026-12-19")
    pending = {"2026-12-19": z[runtime.K + m.BASE + ["idm"]].to_dict("records")}
    for date, form in [(DAY, z.iloc[:0]), (DAY - dt.timedelta(days=1), z)]:
        df, days = runtime.settled(history, pending, form, date)
        assert len(df) == 8 and not days
    df, days = runtime.settled(history, pending, z, DAY)
    assert days == ["2026-12-19"] and len(df) == 16
    np.testing.assert_array_equal(df[m.EVENTS].sum(), [2, 4, 6])


@pytest.mark.parametrize("age", [2, 4])
def test_unseen_horses_and_no_target_quotes(age):
    rows = sample(str(DAY)).assign(age=age, horse_id=list("ijklmnop"))
    for key in set(m.INPUTS) - set(rows):
        rows[key] = 1.0
    history = sample("2026-12-12")
    z, x = m.enrich(rows, history)
    other, y = m.enrich(
        rows.assign(win_odds=2.1, place_odds=15.0, odds10_win=55.0), history
    )
    pd.testing.assert_frame_equal(z, other)
    np.testing.assert_array_equal(x, y)
    assert (z.err_win == 0).all() and not set(m.EVENTS).intersection(z)
    assert (z.form_starts == 0).all()
