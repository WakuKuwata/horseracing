"""The day's job around the arithmetic: what is left out, when it waits, how it is switched on and off."""
import datetime as dt
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.jrdb_morning184 import common as c
from scripts.stable_weight_stage import bundle, job, release, weight

DAY = dt.date(2026, 12, 20)
NOW = dt.datetime.fromisoformat("2026-12-20T08:00:00+09:00")
CATEGORIES = job.x28_release.second_stage.CATEGORIES
NAMES = ["distance", "carried_weight", *CATEGORIES]
RECORD = {"columns": [*NAMES, *weight.COLUMNS], "runs_through": "2026-11-08", "release_sha": "r", "parent_release_sha": "p"}
HORSES = [{"horse_id": f"202410000{i}", "horse_number": i} for i in (1, 2, 3)]


def rows(race):
    return pd.DataFrame({"race_id": race, "horse_id": [h["horse_id"] for h in HORSES], "distance": 1200.0, "carried_weight": [55.0, 56.0, 57.0]}).assign(**dict.fromkeys(CATEGORIES, "1"))


@pytest.fixture
def morning(tmp_path, monkeypatch):
    """Three races; `regenerated` is what the second run of the generator gives back."""
    races = {f"20260605060{i}": rows(f"20260605060{i}") for i in (1, 2, 3)}
    forecasts = {r: {"input_as_of": "2026-12-20T07:35:00+09:00", "post_at": f"2026-12-20T1{i}:00:00+09:00", "horses": HORSES, "forecast_sha": r}
                 for i, r in enumerate(races)}
    sha = {r: job.x28_release._race_inputs_sha(t.astype({"race_id": "string", "horse_id": "string"}), NAMES) for r, t in races.items()}
    monkeypatch.setattr(job, "_forecasts", lambda root, day, now: (forecasts, {"release_sha": "p"}))
    monkeypatch.setattr(job, "_below", lambda day, race, forecast, now: ({"horses": HORSES}, sha[race], {}))
    monkeypatch.setattr(job.s, "artifact_root", lambda _: tmp_path / "forecast")
    monkeypatch.setattr(weight, "recent", lambda *a: (pd.DataFrame(columns=weight.FIELDS), []))
    old = pd.DataFrame({"horse_id": ["2024100001"] * 2, "day": pd.to_datetime(["2026-10-01", "2026-11-08"]), "race_id": ["x", "y"],
                        "weight": [470.0, 480.0], "diff": [0.0, 10.0]})
    (tmp_path / "bundle").mkdir()
    old.to_parquet(tmp_path / "bundle" / bundle.RUNS_FILE)
    given = SimpleNamespace(races=races, first={r: HORSES for r in races})
    run = lambda: job.morning(DAY, RECORD, tmp_path / "bundle", tmp_path / "home", NOW,  # noqa: E731
                              rows_of=lambda *_: (pd.concat(given.races.values(), ignore_index=True), given.first))
    return SimpleNamespace(given=given, run=run, home=tmp_path / "home", forecasts=forecasts)


def test_only_races_reproduced_exactly_are_kept(morning):
    a, b, keep = sorted(morning.given.races)
    morning.given.races[a] = morning.given.races[a].assign(distance=[1200.0, 1200.0, 1400.0])
    morning.given.first[b] = [{**HORSES[0], "win_probability": 0.5}, *HORSES[1:]]
    value = morning.run()
    assert list(value["races"]) == [keep] and value["left_out"] == {a: "ROWS_DIFFER", b: "BASE_VALUES_DIFFER"}
    kept = pd.read_parquet(morning.home / DAY.isoformat() / job.ROWS_FILE)
    assert set(kept.race_id) == {keep} and kept.past_last.tolist()[0] == 480.0 and kept.past_last.isna().sum() == 2


def test_the_heavy_step_is_tried_three_times_and_never_while_the_morning_run_is_writing(morning, monkeypatch):
    morning.given.races = {r: t.assign(distance=1.0) for r, t in morning.given.races.items()}
    for _ in range(job.TRIES):
        with pytest.raises(c.AutomationNotReady, match="NO_RACE_REPRODUCED"):
            morning.run()
    with pytest.raises(c.AutomationNotReady, match="GAVE_UP"):
        morning.run()
    morning.forecasts["202606050601"]["input_as_of"] = "2026-12-20T07:40:00+09:00"
    with pytest.raises(c.AutomationNotReady, match="NOT_READY"):
        morning.run()


def test_a_race_is_looked_at_only_before_its_start_and_only_until_written(morning):
    value = {"races": dict.fromkeys(morning.forecasts, "s")}
    at = lambda text: job.waiting(DAY, morning.home, value, morning.forecasts, dt.datetime.fromisoformat(f"2026-12-20T{text}+09:00"))  # noqa: E731
    first, second, third = sorted(morning.forecasts)  # 10:00, 11:00, 12:00
    assert at("08:00:00") == [] and at("08:30:00") == [first] and at("09:59:00") == [first, second] and at("10:00:00") == [second]
    (morning.home / DAY.isoformat()).mkdir(parents=True)
    (morning.home / DAY.isoformat() / f"{second}.json").write_text("{}")
    assert at("10:45:00") == [third]


def test_switching_on_and_off(tmp_path, monkeypatch):
    staged = tmp_path / "staged"
    for half, anchor, until in (("2026H2", "2026-07-01", "2027-01-01"), ("2027H1", "2027-01-01", "2027-07-01")):
        path = staged / half / bundle.MODEL / "manifest.json"
        path.parent.mkdir(parents=True)
        c.write(path, c.seal({"anchor": anchor, "valid_until": until}, "release_sha"), immutable=True)
    report = tmp_path / "preflight.json"
    c.write(report, c.seal({"tools": release._tools(), "staged": release._staged(staged)}, "report_sha"), immutable=True)
    monkeypatch.setattr("horseracing_eval.stable_forecast.release_for", lambda root, day, now: {"model_version": bundle.PARENT_MODEL, "release_sha": "p"})
    monkeypatch.setattr(bundle, "load", lambda folder, day, parent: (c.read(folder / "manifest.json"), folder))
    home, now = tmp_path / "home", dt.datetime.fromisoformat("2026-12-23T12:00:00+09:00")
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        release.activate(staged, report, dt.date(2026, 12, 23), home=home, now=now)
    first = release.activate(staged, report, dt.date(2026, 12, 26), home=home, now=now)
    assert list(first) == ["2026-12-26", "2027-01-01"] == list(release.activate(staged, report, dt.date(2026, 12, 26), home=home, now=now))
    on = lambda text: (p := job.serving(home, dt.date.fromisoformat(text))) and p.name  # noqa: E731
    assert [on(d) for d in ("2026-12-25", "2026-12-26", "2026-12-31", "2027-01-01", "2027-06-30", "2027-07-01")] == [
        None, "2026-07-01", "2026-07-01", "2027-01-01", "2027-01-01", None]
    assert release.stop(dt.date(2026, 12, 28), home=home, now=now) == ["2026-07-01", "2027-01-01"]
    assert [on(d) for d in ("2026-12-27", "2026-12-28", "2027-01-05")] == ["2026-07-01", None, None]
    with pytest.raises(c.AutomationNotReady, match="NOTHING_TO_STOP"):
        release.stop(dt.date(2026, 12, 29), home=home, now=now)
