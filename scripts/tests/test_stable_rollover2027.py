"""The January continuity (v29-v33, v8/v9, X26) and v34 on top: records, routes and refusals."""

import datetime as dt
import json

import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_rollover2027 import release, stage_release, wiring_edits

JAN = dt.date(2027, 1, 5)
DEC = dt.date(2026, 12, 26)
NOW = dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.UTC)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
        yield tmp_path


def _record(model="m", parent="p", anchor=chain.FROM, until=chain.UNTIL, **extra):
    return {"model": model, "parent_model": parent, "parent_release_sha": "a" * 64, "base_release_sha": "b" * 64,
            "release_sha": "c" * 64, "anchor": anchor, "valid_until": until, **extra}


# ---------------------------------------------------------------- the patch
def test_each_edit_matches_the_present_files_once_or_is_applied():
    assert release.tree() in ("base", "patched")
    with pytest.raises(ValueError, match="ROLLOVER2027_EDIT_ANCHOR"):
        wiring_edits.apply_edits("nothing here", wiring_edits.SERVING)


def test_every_pinned_file_exists_and_covers_the_new_code():
    names = {str(p) for p in release.PINS}
    assert all(__import__("pathlib").Path(p).is_file() for p in names)
    for path in (*chain.CODE, *stage_release.CODE):
        assert str(c.ROOT / path) in names


# ---------------------------------------------------------------- routes
def test_without_records_the_routes_are_the_parents(wired, monkeypatch):
    parent = {"model_version": s.DIRT_EXACT_MODEL}
    monkeypatch.setattr(s, "outcome_stage_parent_for", lambda *a, **k: parent)
    monkeypatch.setattr(s, "flat_dated_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) is parent
    assert s.flat_parent_for(c.ROOT, JAN, now=NOW) is parent
    assert s.obstacle_extended_for(c.ROOT, JAN, now=NOW) is None


def test_stage_is_read_only_over_the_v33_it_names(wired, monkeypatch):
    record = _record(s.OUTCOME_STAGE_MODEL, s.DIRT_EXACT_MODEL, "2026-07-01", "2027-01-01")
    active = chain.marker(record, DEC, NOW)
    _write(s.outcome_stage_path(c.ROOT, DEC, "active"), active)
    parent = {"model_version": s.DIRT_EXACT_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64,
              "valid_until": "2027-01-01"}
    monkeypatch.setattr(s, "outcome_stage_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) == active
    assert s.release_for(c.ROOT, DEC - dt.timedelta(days=1), now=NOW) is parent  # before it takes effect
    parent["release_sha"] = "d" * 64
    with pytest.raises(ValueError, match="STABLE_OUTCOME_STAGE_PARENT_CHANGED"):
        s.release_for(c.ROOT, DEC, now=NOW)


def test_x26_is_the_flat_parent_only_from_january_and_only_over_v16(wired, monkeypatch):
    record = _record(s.FLAT_EXTENDED_MODEL, s.TURF_CLOCK_PROFILE_MODEL)
    active = chain.marker(record, dt.date(2027, 1, 1), NOW)
    _write(s.flat_extended_path(c.ROOT, JAN, "active"), active)
    parent = {"model_version": s.TURF_CLOCK_PROFILE_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64}
    monkeypatch.setattr(s, "flat_dated_parent_for", lambda *a, **k: parent)
    assert s.flat_parent_for(c.ROOT, JAN, now=NOW) == active
    assert s.flat_parent_for(c.ROOT, dt.date(2026, 12, 31), now=NOW) is parent
    assert s.flat_parent_for(c.ROOT, dt.date(2027, 7, 1), now=NOW) is parent
    parent["model_version"] = s.FLAT_EXPOSURE_SPECIALIST_MODEL
    with pytest.raises(ValueError, match="STABLE_FLAT_EXTENDED_PARENT_CHANGED"):
        s.flat_parent_for(c.ROOT, JAN, now=NOW)


# ---------------------------------------------------------------- records
def test_marker_must_be_dated_before_it_takes_effect_and_inside_its_half():
    record = _record()
    assert chain.marker(record, dt.date(2027, 1, 1), NOW)["effective_date"] == "2027-01-01"
    for day in (dt.date(2026, 12, 23), dt.date(2026, 12, 31), dt.date(2027, 7, 1)):
        with pytest.raises(Exception, match="EXTENSION_EFFECTIVE_DATE"):
            chain.marker(record, day, NOW)


def test_a_repeated_activation_keeps_the_first_record_and_refuses_another_release(tmp_path):
    path, record = tmp_path / "active.json", _record()
    first = release._record(path, chain.marker(record, dt.date(2027, 1, 1), NOW))
    later = NOW + dt.timedelta(hours=1)
    assert release._record(path, chain.marker(record, dt.date(2027, 1, 1), later)) == first
    with pytest.raises(Exception, match="ROLLOVER2027_ACTIVE_CONFLICT"):
        release._record(path, chain.marker({**record, "release_sha": "e" * 64}, dt.date(2027, 1, 1), later))


def test_extension_record_must_name_the_july_release(tmp_path, monkeypatch):
    monkeypatch.setattr(chain, "_evidence", lambda: chain.EVIDENCE_SHA)
    july = {"model": s.DIRT_EXACT_MODEL, "release_sha": "f" * 64, "base_release_sha": "b" * 64}
    body = {k: v for k, v in _record(s.DIRT_EXACT_MODEL, s.DIRT_PODIUM_MODEL).items() if k != "release_sha"}
    record = c.seal({**body, "schema": chain.SCHEMA, "trained_anchor": chain.TRAINED, "trained_release_sha": "f" * 64,
                     "refitted": False, "evidence_sha": chain.EVIDENCE_SHA, "target_market_prices_used": False,
                     "code_sha": chain._code_sha()}, "release_sha")
    _write(tmp_path / "manifest.json", record)
    active = chain.marker(record, dt.date(2027, 1, 1), NOW)
    assert chain._verified(tmp_path, active, s.DIRT_EXACT_MODEL, july) == record
    for changed in ({**july, "release_sha": "0" * 64}, {**july, "base_release_sha": "0" * 64}):
        with pytest.raises(Exception, match="EXTENSION_BINDING"):
            chain._verified(tmp_path, active, s.DIRT_EXACT_MODEL, changed)
    with pytest.raises(Exception, match="EXTENSION_BINDING"):
        chain._verified(tmp_path, {**active, "parent_release_sha": "0" * 64}, s.DIRT_EXACT_MODEL, july)


def test_extended_does_nothing_in_december_and_restores_every_loader():
    before = [runtime.load for _, _, runtime in chain.layers()]
    with chain.extended(c.ROOT, dt.date(2026, 12, 31)):
        assert [runtime.load for _, _, runtime in chain.layers()] == before
    with chain.extended(c.ROOT, JAN):
        assert all(runtime.load is not old for (_, _, runtime), old in zip(chain.layers(), before, strict=True))
    assert [runtime.load for _, _, runtime in chain.layers()] == before


# ---------------------------------------------------------------- the dirt layer's own errors
def _saved_race(root, date, race, rows, *, unsettled=None):
    folder = root / date / s.DIRT_ROLLING_MODEL
    inputs = c.seal({"release_sha": "c" * 64, "dirt_rolling": {"unsettled": rows if unsettled is None else unsettled}}, "input_sha")
    _write(folder / "inputs" / f"{inputs['input_sha']}.json", inputs)
    _write(folder / f"{race}.json", {"input_sha": inputs["input_sha"], "release_sha": "c" * 64,
                                     "horses": [{"horse_id": r["horse_id"]} for r in rows]})


@pytest.fixture
def forecasts(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    return tmp_path


def _tape(date, race, n=3):
    return [{"race_date": date, "race_id": race, "horse_id": f"h{i}", "horse_number": i, "new_win": 1 / n} for i in range(n)]


def test_recorded_errors_take_each_race_from_the_inputs_its_forecast_names(forecasts):
    a, b = _tape("2026-12-26", "R1"), _tape("2026-12-26", "R2")
    _saved_race(forecasts, "2026-12-26", "R1", a, unsettled=a + b)  # a run that saw both races but wrote only R1
    _saved_race(forecasts, "2026-12-26", "R2", b)
    _saved_race(forecasts, "2026-12-20", "R0", _tape("2026-12-20", "R0"))  # already in the July release
    _saved_race(forecasts, "2027-01-05", "R9", _tape("2027-01-05", "R9"))  # the day itself
    out = chain.recorded_errors(c.ROOT, "2026-12-20", JAN)
    assert list(out) == ["2026-12-26"] and sorted(r["race_id"] for r in out["2026-12-26"]) == ["R1"] * 3 + ["R2"] * 3


def test_recorded_errors_skip_turf_and_refuse_another_field(forecasts):
    turf = _tape("2026-12-26", "T1")
    _saved_race(forecasts, "2026-12-26", "T1", turf, unsettled=[])
    assert chain.recorded_errors(c.ROOT, "2026-12-20", JAN) == {}
    _saved_race(forecasts, "2026-12-26", "R1", _tape("2026-12-26", "R1"), unsettled=_tape("2026-12-26", "R1", 2))
    with pytest.raises(Exception, match="EXTENSION_ERRORS_FIELD"):
        chain.recorded_errors(c.ROOT, "2026-12-20", JAN)


def test_recorded_errors_are_settled_by_formal_results_seven_days_later(forecasts):
    import pandas as pd

    from scripts.dirt_rolling import runtime

    rows = _tape("2026-12-26", "R1")
    _saved_race(forecasts, "2026-12-26", "R1", rows)
    history = pd.DataFrame([{**_tape("2026-12-13", "R0", 1)[0], "track_code": 2}])
    form = pd.DataFrame([{**{k: r[k] for k in ("race_date", "race_id", "horse_id", "horse_number")},
                          "finish_order": i + 1, "track_code": 2} for i, r in enumerate(rows)])
    pending = chain.recorded_errors(c.ROOT, "2026-12-20", JAN)
    settled, added = runtime.settled(history, pending, form, JAN)
    assert added == ["2026-12-26"] and settled.win.fillna(False).sum() == 1 and len(settled) == 4
    assert runtime.settled(history, pending, form, dt.date(2027, 1, 1))[1] == []  # six days: not yet


# ---------------------------------------------------------------- the stage
def test_stage_release_binds_its_parent_and_files():
    folder = c.ROOT / "artifacts/stable-rollover2027/staging-v1/2026H2" / stage_release.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in stage_release.BIND}
    stage_release.load(folder, active, DEC)
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DEC), (active, JAN)):
        with pytest.raises(Exception, match="STAGE_RELEASE_BINDING"):
            stage_release.load(folder, bad, day)


def test_the_parent_is_published_before_the_stage_and_a_stage_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(stage_release, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="STAGE_PUBLISH_FAILED: ArithmeticError"):
        stage_release.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3},
                                      c.ROOT, {}, {}, DEC, NOW, clock=lambda: NOW, kyi_member=None)
    assert done == [1]
