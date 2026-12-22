"""Exercise the v33 activation boundary and the v32 suppression rules."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s
from scripts.dirt_exact import runtime, deploy
from scripts.jrdb_morning184 import common as c


DAY = dt.date(2026, 12, 23)
NOW = dt.datetime(2026, 12, 22, 12, tzinfo=s.JST)


def test_release_selects_eligible_dates_and_binds_parent(tmp_path, monkeypatch):
    with deploy.wiring():
        parent = dict(
            model_version=s.DIRT_PODIUM_MODEL,
            release_sha="a" * 64,
            base_release_sha="b" * 64,
            valid_until="2027-01-01",
        )
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path.resolve())
        monkeypatch.setattr(s, "dirt_exact_parent_for", lambda *a, **kw: parent.copy())
        record = c.seal(
            dict(
                model=s.DIRT_EXACT_MODEL,
                parent_model=s.DIRT_PODIUM_MODEL,
                parent_release_sha=parent["release_sha"],
                base_release_sha=parent["base_release_sha"],
                anchor="2026-07-01",
                valid_until=parent["valid_until"],
            ),
            "release_sha",
        )
        with pytest.raises(ValueError, match="EFFECTIVE_DATE"):
            deploy.marker(record, NOW.date(), NOW)
        active = deploy.marker(record, DAY, NOW)
        c.write(s.dirt_exact_path(tmp_path, DAY, "active"), active)
        assert s.release_for(tmp_path, DAY, now=NOW) == active
        for d in (DAY - dt.timedelta(days=1), dt.date(2027, 1, 1)):
            assert s.release_for(tmp_path, d, now=NOW) == parent
        parent["release_sha"] = "c" * 64
        with pytest.raises(ValueError, match="PARENT_CHANGED"):
            s.release_for(tmp_path, DAY, now=NOW)
        c.write(
            s.dirt_exact_path(tmp_path, DAY, "stop"),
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


def test_runtime_limited_to_parent_selection(tmp_path, monkeypatch):
    with deploy.wiring():
        parent = dict(
            model_version=s.DIRT_PODIUM_MODEL,
            release_sha="a" * 64,
            base_release_sha="b" * 64,
        )
        child = dict(
            parent_model=parent["model_version"],
            parent_release_sha=parent["release_sha"],
            base_release_sha=parent["base_release_sha"],
        )
        fit = dict(
            anchor="2026-07-01",
            cutoff="2026-06-23",
            fit_sha="c" * 64,
            weight=[0.3, 0.3, 0.1],
            recipe="direct_fixed_10",
            target_market_prices_used=False,
        )
        monkeypatch.setattr(runtime, "load", lambda *args: fit)
        monkeypatch.setattr(
            runtime.features, "build", lambda rows, *args, **kw: rows.copy()
        )
        rows = pd.concat(
            [
                pd.DataFrame(
                    dict(
                        race_date=str(DAY),
                        race_id=k,
                        horse_id=np.arange(n),
                        horse_number=np.arange(n) + 1,
                        track_code=t,
                        field_size=n,
                    )
                )
                for k, t, n in [
                    ("held", 2, 9),
                    ("turf", 1, 8),
                    ("dirt", 2, 8),
                    ("small", 2, 7),
                ]
            ],
            ignore_index=True,
        )
        stock = np.arange(1, 4) / rows.field_size.to_numpy()[:, None]

        def predict(q, v30, v32, fit):
            assert q.race_id.eq("dirt").all()
            assert np.array_equal(v30, v32 * 0.9)
            v32[0, 1] += 0.01
            v32[1, 1] -= 0.01
            return v32

        monkeypatch.setattr(runtime.model, "correct", predict)
        args = (
            tmp_path,
            child,
            parent,
            rows,
            DAY,
            NOW,
            None,
            [],
            {},
            stock * 0.9,
            stock,
            dict(applied=["dirt", "small", "turf"]),
        )
        p, proof = runtime.correct(*args)
        assert proof["held"] == ["held"] and proof["applied"] == ["dirt"]
        np.testing.assert_array_equal(
            p[rows.race_id.ne("dirt")], stock[rows.race_id.ne("dirt")]
        )
        assert abs(p - stock).max() > 0
        monkeypatch.setattr(
            runtime.model, "correct", lambda q, v30, v32, fit: v32 * 0.95
        )
        with pytest.raises(ValueError, match="DIRT_EXACT_SCOPE"):
            runtime.correct(*args)
