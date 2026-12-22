"""Coverage of the v32 probability contract and bounded parent selection."""

import datetime as dt
import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s
from scripts.jrdb_morning184 import common as c
from scripts.dirt_podium import model as m, deploy

DAY = dt.date(2026, 12, 22)
NOW = dt.datetime(2026, 12, 21, 19, tzinfo=s.JST)


def test_route(tmp_path, monkeypatch):
    with deploy.wiring():
        parent = dict(
            model_version=s.TURF_PODIUM_MODEL,
            release_sha="a" * 64,
            base_release_sha="b" * 64,
            valid_until="2027-01-01",
        )
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path.resolve())
        monkeypatch.setattr(s, "dirt_podium_parent_for", lambda *a, **kw: parent.copy())
        record = c.seal(
            dict(
                model=s.DIRT_PODIUM_MODEL,
                parent_model=parent["model_version"],
                parent_release_sha=parent["release_sha"],
                base_release_sha=parent["base_release_sha"],
                anchor="2026-07-01",
                valid_until=parent["valid_until"],
            ),
            "release_sha",
        )
        active = deploy.marker(record, DAY, NOW)
        c.write(s.dirt_podium_path(tmp_path, DAY, "active"), active)
        assert s.release_for(tmp_path, DAY, now=NOW) == active
        for stamp in (DAY - dt.timedelta(days=1), dt.date(2027, 1, 1)):
            assert s.release_for(tmp_path, stamp, now=NOW) == parent
        parent["release_sha"] = "c" * 64
        with pytest.raises(ValueError, match="PARENT_CHANGED"):
            s.release_for(tmp_path, DAY, now=NOW)
        c.write(
            s.dirt_podium_path(tmp_path, DAY, "stop"),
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


def test_dirt_joint_strength_scope_and_prices():
    n = len(m.FEATURES)
    beta = np.zeros((n + 1, 3))
    beta[m.FEATURES.index("idm") + 1, 0] = np.log(2)
    spec = dict(features=m.FEATURES, center=np.zeros(n), scale=np.ones(n))
    fit = dict(
        recipe=m.RECIPE, weight=[0.5, 0.3, 0.5], model=dict(spec=spec, beta=beta)
    )
    frames = []
    for rid, size, track in [("a", 8, 2), ("b", 7, 2), ("c", 14, 1)]:
        card = pd.DataFrame(0.0, index=range(size), columns=m.INPUTS)
        card.loc[0, "idm"] = 1.0
        frames.append(card.assign(race_id=rid, track_code=track, field_size=size))
    z = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=201)
    before = np.arange(1, 4) / z.field_size.to_numpy()[:, None]
    after = m.correct(z, before, fit)
    target = z.race_id.eq("a")
    np.testing.assert_array_equal(after[~target], before[~target])
    assert after[target & z.idm.eq(1), 0].item() == pytest.approx(0.5 / 8 + 0.5 * 2 / 9)
    # For the only tilted horse the second and third slot probabilities are each 1/9.
    np.testing.assert_allclose(
        after[target & z.idm.eq(1)][0, 1:],
        [0.7 * 2 / 8 + 0.3 * 3 / 9, 0.5 * 3 / 8 + 0.5 * 4 / 9],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(after[target].sum(0), [1, 2, 3], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        after,
        m.correct(
            z.assign(jra_win_odds=3.0, win_odds=999.0, place_odds=200.0), before, fit
        ),
    )
    with pytest.raises(ValueError, match="ROSTER"):
        m.correct(z.assign(field_size=14), before, fit)
    with pytest.raises(ValueError, match="INPUT"):
        m.correct(z, before, {**fit, "weight": 0.5})


def test_crossing_limit_is_per_race():
    # Two permutations of the ranked probabilities put the same horse first in
    # one and outside the top three in the other.
    base = np.array(
        [[0.01, 0.02, 0.05], [0.95, 0.96, 0.97], [0.02, 0.96, 0.98], [0.02, 0.06, 1.0]]
    )
    np.testing.assert_allclose(base.sum(0), [1.0, 2.0, 3.0])
    head = base[[1, 0, 2, 3]]
    fixed = 0.5 * (base + head)
    new = m._blend(base, head)
    np.testing.assert_allclose(new.sum(0), [1.0, 2.0, 3.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(new[:, [0, 2]], fixed[:, [0, 2]], rtol=0, atol=1e-12)
    assert np.diff(new, axis=1).min() >= 0
    assert new[0, 0] < new[0, 1] < fixed[0, 1]
