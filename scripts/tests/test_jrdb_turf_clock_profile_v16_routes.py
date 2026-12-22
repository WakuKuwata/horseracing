import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as forecast, stable_slots as slots

from scripts.jrdb_archive200 import stable_forecast as publisher
from scripts.jrdb_morning184 import common
from scripts.tests import test_jrdb_obstacle_collateral_v7_routes as obstacle_v7
from scripts.tests import test_jrdb_recent_teacher_routes as recent
from scripts.tests import test_jrdb_turf_connection_routes as turf_v15
from scripts.tests.test_jrdb_adopted_draw_and_idm_routes import (
    BASELINE_SHA,
    DAY,
    DIRT,
    NOW,
    POST,
    activate,
    stronger_first,
    uniform,
)
from scripts.tests.test_jrdb_adopted_pace_clock_routes import (
    read,
    stronger_second,
    stub_package,
)
from scripts.tests.test_jrdb_dirt_opponent_v11_routes import (
    DIRT_FALLBACK,
    _official_quote,
)
from scripts.tests.test_jrdb_turf_clock_v10_routes import TURF

published_v11 = turf_v15.published_v11
published_weight = turf_v15.published_weight
published_recent_flat = turf_v15.published_recent_flat
amplified = turf_v15.amplified
connection = turf_v15.connection

V16_SHA = "8" * 64
CANDIDATE = "b18ff06939df70c0"


def _marker(root, *, effective=DAY, parent_sha=turf_v15.V15_SHA, base_sha=BASELINE_SHA):
    return activate(
        forecast.turf_clock_profile_activation_path(root),
        forecast.TURF_CLOCK_PROFILE_MODEL,
        V16_SHA,
        effective=effective,
        base_release_sha=base_sha,
        turf_connection_release_sha=parent_sha,
    )


def test_clock_profile_effective_date_and_v15_parent_without_changing_v7(
    tmp_path, connection
):
    shift = turf_v15.obstacle_shift_marker(tmp_path)
    _, v7 = obstacle_v7._enable(tmp_path, shift)
    following = DAY + dt.timedelta(days=1)
    active = _marker(tmp_path, effective=following)
    assert forecast.release_for(tmp_path, DAY, now=NOW) == connection.child
    assert forecast.release_for(tmp_path, following, now=NOW) == active
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == v7

    for mismatch in ({"parent_sha": BASELINE_SHA}, {"base_sha": turf_v15.V15_SHA}):
        _marker(tmp_path, effective=following, **mismatch)
        with pytest.raises(
            ValueError, match="STABLE_TURF_CLOCK_PROFILE_PARENT_RELEASE_CHANGED"
        ):
            forecast.release_for(tmp_path, following, now=NOW)
        assert forecast.release_for(tmp_path, DAY, now=NOW) == connection.child
        assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == v7

    _marker(tmp_path, effective=following)
    parent = forecast.turf_connection_activation_path(tmp_path)
    before = parent.read_bytes()
    parent.unlink()
    with pytest.raises(
        ValueError, match="STABLE_TURF_CLOCK_PROFILE_PARENT_RELEASE_CHANGED"
    ):
        forecast.release_for(tmp_path, following, now=NOW)
    parent.write_bytes(before)
    forecast.turf_clock_profile_activation_path(tmp_path).unlink()
    assert forecast.release_for(tmp_path, following, now=NOW) == connection.child
    assert forecast.obstacle_release_for(tmp_path, following, now=NOW) == v7


@pytest.fixture
def clock_profile(tmp_path, monkeypatch, connection):
    child = _marker(tmp_path)
    immutable = {
        path: content
        for version in (
            forecast.FLAT_RECENT_TEACHER_MODEL,
            forecast.TURF_MATCHUP_AMPLIFIED_MODEL,
            forecast.TURF_CONNECTION_MODEL,
        )
        for race in (TURF, DIRT, DIRT_FALLBACK)
        for path, content in recent._snapshot_bytes(tmp_path, race, version).items()
    }
    receipts = [{"race_date": "2026-11-20", "sha256": BASELINE_SHA}]
    history = publisher._history_with_form
    passed_form = []

    def history_with_form(*args):
        rows, _, previous_sha, form = history(*args)
        passed_form.append(form)
        return rows, receipts, previous_sha, form

    monkeypatch.setattr(publisher, "_history_with_form", history_with_form)
    proof = {"candidate": CANDIDATE, "parent_release_sha": turf_v15.V15_SHA}
    data = connection.data
    data.calls.clear()

    def mix(
        root,
        active,
        parent,
        rows,
        sizes,
        incumbent,
        day,
        cutoff,
        *,
        form=None,
        history_receipts=None,
        parent_fallback=None,
        on_fallback=None,
        on_proof=None,
        directory=None,
    ):
        assert (root, active, parent, day, cutoff) == (
            tmp_path,
            child,
            connection.child,
            DAY,
            NOW,
        )
        assert form is passed_form[-1] and history_receipts is receipts
        assert directory is None
        np.testing.assert_array_equal(sizes, [8, 8, 8])
        np.testing.assert_array_equal(
            incumbent, np.vstack((stronger_first(), stronger_first(), uniform()))
        )
        assert parent_fallback[DIRT_FALLBACK] == recent.FLAT_FALLBACK[DIRT_FALLBACK]
        result = incumbent.copy()
        result[rows.race_id.eq(TURF).to_numpy()] = stronger_second()
        on_fallback({})
        on_proof(proof)
        data.calls.append("v16")
        return result

    stub_package(monkeypatch, "stable_turf_clock_profile_release", mix=mix)
    result = turf_v15.publish(data, tmp_path)
    return SimpleNamespace(
        data=data,
        child=child,
        immutable=immutable,
        result=result,
        receipts=receipts,
        proof=proof,
    )


def test_clock_profile_publisher_preserves_v15_and_dirt(tmp_path, clock_profile):
    assert clock_profile.result["races_written"] == 3
    assert clock_profile.data.calls == [
        "v9",
        "v10",
        "v11",
        "v12",
        "v13",
        "v14",
        "v15",
        "v16",
    ]
    assert all(
        path.read_bytes() == old for path, old in clock_profile.immutable.items()
    )
    for race in (TURF, DIRT, DIRT_FALLBACK):
        parent = read(tmp_path, race, forecast.TURF_CONNECTION_MODEL)
        child = read(tmp_path, race, forecast.TURF_CLOCK_PROFILE_MODEL)
        assert child["release_sha"] == V16_SHA
        assert (child["horses"] != parent["horses"]) is (race == TURF)
        proof = recent._proof(tmp_path, race, child)
        assert proof["recent_formal_sed"] == clock_profile.receipts
        assert proof["target_market_prices_used"] is False
        assert proof["parent_release_sha"] == turf_v15.V15_SHA
        assert proof["turf_connection"] == {"applied_fields": 1}
        assert proof["turf_clock_profile"] == clock_profile.proof
        assert proof["turf_clock_profile_fallback"] == {}
    assert turf_v15.publish(clock_profile.data, tmp_path)["races_written"] == 0
    assert clock_profile.data.calls.count("v16") == 1


@pytest.mark.parametrize("offset", (None, *slots.OFFSETS))
def test_clock_profile_slot_uses_v16_even_after_restoring_v15(
    tmp_path, clock_profile, offset
):
    common.write(
        slots.activation_path(tmp_path),
        slots.seal(
            {"schema_version": slots.SCHEMA, "activated_at": NOW.isoformat()},
            "activation_sha",
        ),
    )
    nominal = slots.nominal_time(DAY, POST, offset)
    observed = nominal + dt.timedelta(seconds=25)
    decided = observed + dt.timedelta(seconds=2)
    runners = clock_profile.data.rows.loc[lambda frame: frame.race_id.eq(TURF)]
    quote = {
        **_official_quote(runners, offset, nominal, observed, "v16"),
        "race_id": TURF,
    }
    decision = slots.build(tmp_path, DAY, TURF, offset, quote, decided=decided)
    assert (decision["model_version"], decision["release_sha"]) == (
        forecast.TURF_CLOCK_PROFILE_MODEL,
        V16_SHA,
    )
    for row, probabilities in zip(decision["rows"], stronger_second(), strict=True):
        assert [row[key] for key in forecast.PROBABILITIES] == pytest.approx(
            probabilities
        )
        assert row["win_expected_return"] == pytest.approx(probabilities[0] * 8)
        assert row["place_expected_return_low"] == pytest.approx(probabilities[2] * 2)
        assert row["place_expected_return_high"] == pytest.approx(probabilities[2] * 3)

    stored = common.write(
        tmp_path / quote["event_key"] / slots.DECISION, decision, immutable=True
    )
    forecast.turf_clock_profile_activation_path(tmp_path).unlink()
    original = slots.read_probability(tmp_path, DAY, TURF, now=decided, post=POST)
    assert original["model_version"] == forecast.TURF_CONNECTION_MODEL
    assert (
        slots.read_decision(tmp_path, stored, DAY, TURF, offset, now=decided)
        == decision
    )


def test_clock_profile_api_quote_changes_only_expected_return(
    tmp_path, monkeypatch, clock_profile
):
    api = pytest.importorskip("horseracing_api.routers.stable_forecast")
    rows = clock_profile.data.rows.loc[lambda frame: frame.race_id.eq(TURF)]
    field = set(rows[["horse_id", "horse_number"]].itertuples(index=False, name=None))
    now = SimpleNamespace(now=lambda _: NOW, fromisoformat=dt.datetime.fromisoformat)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "dt", SimpleNamespace(datetime=now, UTC=dt.UTC))
    monkeypatch.setattr(
        api,
        "get_race",
        lambda *_: SimpleNamespace(race_date=DAY, post_time=POST, track_type="芝"),
    )
    monkeypatch.setattr(api, "current_entry_keys", lambda *_: field)
    monkeypatch.setattr(api, "latest_quote", lambda *_, **__: None)
    expected = api.stable_forecast(TURF, None)
    assert (expected.status, expected.model_version) == (
        "ready",
        forecast.TURF_CLOCK_PROFILE_MODEL,
    )
    for win, low, high in ((8, 2, 3), (19, 4, 6)):
        quote = SimpleNamespace(
            prices=dict.fromkeys(
                field, SimpleNamespace(win=win, place_low=low, place_high=high)
            ),
            official_at=NOW,
            observed_at=NOW,
        )
        monkeypatch.setattr(api, "latest_quote", lambda *_, **__: quote)
        for before, after in zip(
            expected.horses, api.stable_forecast(TURF, None).horses, strict=True
        ):
            assert all(
                getattr(before, key) == getattr(after, key)
                for key in forecast.PROBABILITIES
            )
            assert after.win_expected_return == pytest.approx(
                after.win_probability * win
            )
            assert after.place_expected_return_low == pytest.approx(
                after.top3_probability * low
            )
            assert after.place_expected_return_high == pytest.approx(
                after.top3_probability * high
            )
