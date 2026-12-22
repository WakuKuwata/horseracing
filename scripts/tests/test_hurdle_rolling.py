"""Checks for the ordered podium, the price boundary, and bounded activation."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s
from horseracing_training import field_anchor as anchor

from scripts.hurdle_rolling import model, deploy
from scripts.jrdb_morning184 import common as c


def test_activation(tmp_path, monkeypatch):
    day = dt.date(2026, 12, 22)
    now = dt.datetime(2026, 12, 21, 14, tzinfo=s.JST)
    with deploy.wiring():
        parent = dict(
            model_version=s.OBSTACLE_HALFYEAR_MODEL,
            release_sha="a" * 64,
            base_release_sha="b" * 64,
            valid_until="2027-01-01",
        )
        monkeypatch.setattr(s, "obstacle_parent_for", lambda *args, **kw: parent.copy())
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path.resolve())
        record = c.seal(
            dict(
                model=s.OBSTACLE_FIELD_MODEL,
                track_code=3,
                anchor="2026-07-01",
                parent_release_sha=parent["release_sha"],
                parent_model=parent["model_version"],
                base_release_sha=parent["base_release_sha"],
                valid_until=parent["valid_until"],
            ),
            "release_sha",
        )
        active = deploy.marker(record, day, now)
        c.write(s.obstacle_field_path(tmp_path, day, "active"), active)
        for stamp in [now.date(), dt.date(2027, 1, 1)]:
            assert s.obstacle_release_for(tmp_path, stamp, now=now) == parent
        assert s.obstacle_release_for(tmp_path, day, now=now) == active
        parent["release_sha"] = "c" * 64
        with pytest.raises(ValueError, match="PARENT_CHANGED"):
            s.obstacle_release_for(tmp_path, day, now=now)
        c.write(
            s.obstacle_field_path(tmp_path, day, "stop"),
            c.seal(
                dict(
                    active_sha=active["active_sha"],
                    stopped_at=now.isoformat(),
                    stop_from=str(day),
                ),
                "stop_sha",
            ),
        )
        assert s.obstacle_release_for(tmp_path, day, now=now) == parent


def test_asof():
    history = pd.DataFrame(
        dict(
            horse_id=["a"] * 3,
            when=np.array(
                ["2026-11-01", "2026-12-13", "2026-12-14"], dtype="datetime64[D]"
            ).astype(int),
            ordinal=[1.0, 2.0, 3.0],
        )
    )
    q = pd.DataFrame(dict(horse_id=["a", "b"], race_date="2026-12-20"))
    take, _ = anchor._memory(q, history)
    np.testing.assert_equal(take("ordinal"), [[2.0, 1.0, np.nan], [np.nan] * 3])


@pytest.mark.parametrize("n", [6, 12])
def test_joint(n):
    raw = np.tile(np.arange(1, 4) / n, (n, 1))
    frame = pd.DataFrame(
        dict(
            race_id="a",
            jump_starts=[2] + [0] * (n - 1),
            op=0,
            promoted=0,
            idm_gap=0.0,
            one=0.0,
            last_clock=0.0,
            two=[1.0] + [0.0] * (n - 1),
        )
    )

    def head(width):
        return dict(
            scaler=dict(features=["two"], center=[0.0], scale=[1.0]),
            beta=np.zeros((2, width)),
        )

    models = {k: head(4) for k in ["common", "maiden", "weak", "open"]}
    models["extra"] = {k: head(4) for k in ["promo", "veteran"]}
    models["joint"] = head(3)
    models["joint"]["beta"][1, 0] = np.log(2)
    p = model.predict(frame, raw, models)
    np.testing.assert_allclose(p.sum(0), [1, 2, 3], rtol=0, atol=1e-12)
    assert model.mass(p).min() > 0
    assert p[0, 0] == pytest.approx(0.9 / n + 0.1 * 2 / (n + 1))
    np.testing.assert_array_equal(
        model.predict(frame.assign(win_odds=222.0, place_odds=100.0), raw, models), p
    )
    np.testing.assert_array_equal(model.predict(frame.assign(op=1), raw, models), raw)
    np.testing.assert_array_equal(
        model.predict(frame.assign(jump_starts=3), raw, models), raw
    )
