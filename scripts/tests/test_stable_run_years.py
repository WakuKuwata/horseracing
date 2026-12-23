"""v44 and v45: v42's reading with other coefficients and trees. Publication, routes, records, refusals.
The scores and the confirmed values are compared with the study's by `release check`."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import second_stage as S
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_run_years import bundle, release, weight_job, weight_release

DEC, NOW = dt.date(2026, 12, 26), dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.UTC)
SEVEN, POST = dt.datetime(2026, 12, 26, 7, 35, tzinfo=s.JST), "2026-12-26T15:00:00+09:00"
RID, IDS = "202606010101", [f"{i:010d}" for i in range(8)]


def _horses(seed=7):
    n = len(IDS)
    win = np.random.default_rng(seed).dirichlet(np.ones(n) * 5)
    p = {S.HEADS[0]: win, **{h: S.keep_sum(np.clip(win * k, 1e-3, .97), np.zeros(n, int), pd.Series({0: min(k, n - .5)})) for h, k in zip(S.HEADS[1:], (2., 3.), strict=True)}}
    return [{"horse_id": h, "horse_number": i + 1, **{k: float(p[k][i]) for k in S.HEADS}} for i, h in enumerate(IDS)]


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
        yield tmp_path


# ---------------------------------------------------------------- one morning
@pytest.fixture
def morning(wired, monkeypatch):
    """One race written up to v42; the scores of the new coefficients are given."""
    base = wired / DEC.isoformat()
    gaps = c.seal({"race_id": RID}, "carry_record_sha")
    read = c.seal({"race_id": RID, "carry_record_sha": gaps["carry_record_sha"], "reason": None, "horses": [{"horse_id": h, "runs": ["2026-12-05"]} for h in IDS]}, "past_record_sha")
    raw = c.seal({"kind": "v42"}, "input_sha")
    common = {"race_id": RID, "post_at": POST, "input_as_of": SEVEN.isoformat(), "input_sha": raw["input_sha"]}
    under = c.seal({**common, "model_version": bundle.UNDER_MODEL, "release_sha": "6" * 64, "horses": _horses()}, "forecast_sha")
    parent = c.seal({**common, "model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64, "horses": _horses(9)}, "forecast_sha")
    applied = c.seal({"forecast_sha": parent["forecast_sha"], "under_forecast_sha": under["forecast_sha"], "past_record_sha": read["past_record_sha"]}, "applied_sha")
    v42 = base / bundle.PARENT_MODEL
    for path, value in ((base / bundle.UNDER_MODEL / f"{RID}.json", under), (v42 / f"{RID}.json", parent), (v42 / "applied" / f"{RID}.json", applied),
                        (v42 / "past" / f"{RID}.json", read), (v42 / "inputs" / f"{raw['input_sha']}.json", raw), (base / bundle.CARRY_MODEL / "carry" / f"{RID}.json", gaps)):
        _write(path, value)
    record = {"parent_release_sha": "2" * 64, "under_release_sha": "6" * 64, "release_sha": "4" * 64, "files": {bundle.MODEL_FILE: "m" * 64}}
    state = SimpleNamespace(base=base, under=under, parent=parent, note={"reason": None, "horses": [
        {"horse_id": h, "runs": ["2026-12-05"], "win": .1 * (i == 0), "top3": .05 * (i == 0)} for i, h in enumerate(IDS)]})
    monkeypatch.setattr(bundle, "load", lambda *a: (record, {}))
    monkeypatch.setattr(bundle.deep, "load", lambda *a: ({}, {}))
    monkeypatch.setattr(bundle.deep, "sources", lambda *a: {"files": [], "missing": {}, "reason": None})
    monkeypatch.setattr(bundle.deep, "race_note", lambda *a: state.note)
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    rows = pd.DataFrame({"race_id": RID, "horse_id": IDS, "jockey_id": "j", "track_code": 1, "distance": 1600, "idm": 40.})

    def publish(at=SEVEN):
        return bundle.publish(c.ROOT, {}, {"model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64}, DEC, rows, clock=lambda: at)

    state.publish, state.path = publish, base / bundle.MODEL / f"{RID}.json"
    return state


def test_v44_is_v36_moved_by_its_own_record_and_is_written_once(morning):
    assert morning.publish() == 1
    made, raw = c.sealed(c.read(morning.path), "forecast_sha"), morning.path.read_bytes()
    assert made["horses"] == bundle.pool.displayed(morning.under["horses"], morning.parent["horses"], morning.note)[0] != morning.parent["horses"]
    assert made["model_version"] == bundle.MODEL and made["release_sha"] == "4" * 64
    applied = c.sealed(c.read(morning.path.parent / "applied" / f"{RID}.json"), "applied_sha")
    assert applied["parent_forecast_sha"] == morning.parent["forecast_sha"] and applied["under_forecast_sha"] == morning.under["forecast_sha"]
    assert morning.publish() == 0 and morning.path.read_bytes() == raw


def test_a_race_without_sources_keeps_v42_and_a_started_race_is_left(morning):
    morning.note = {"reason": "X", "horses": [{"horse_id": h, "runs": [], "win": 0., "top3": 0.} for h in IDS]}
    assert morning.publish(dt.datetime.fromisoformat(POST)) == 0
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]


def test_other_runs_than_v42s_are_refused(morning):
    morning.note["horses"][3]["runs"] = ["2026-11-28"]
    with pytest.raises(ValueError, match="RUN_YEARS_RECORD"):
        morning.publish()


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="RUN_YEARS_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DEC, None, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    assert order[-2:] == (s.RUN_READING_MODEL, s.RUN_YEARS_MODEL)
    for i in range(len(order)):  # race i is written up to order[i]
        for model in order[:i + 1]:
            _write(s.forecast_path(c.ROOT, DEC, f"20260601010{i}", model=model), {"post_at": POST, "input_as_of": SEVEN.isoformat()})
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    serving, nine = {}, SEVEN.replace(hour=9, minute=0)
    monkeypatch.setattr(s, "release_for", lambda *a, **k: serving)
    for left, model in enumerate(order):
        serving["model_version"] = model
        assert len(bundle.waiting(c.ROOT, DEC, nine)) == left
        assert bundle.retry_cutoff(c.ROOT, DEC, nine, nine) == (SEVEN if left else nine)


def test_the_route_is_v42_without_a_record_and_v44_only_over_the_v42_it_names(wired, monkeypatch):
    parent = {"model_version": s.RUN_READING_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-01-01"}
    monkeypatch.setattr(s, "run_years_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2026-07-01", "valid_until": "2027-01-01"}, DEC, NOW)
    _write(s.run_years_path(c.ROOT, DEC, "active"), active)
    assert s.release_for(c.ROOT, DEC, now=NOW) == active and s.release_for(c.ROOT, DEC - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.RUN_POOL_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_RUN_YEARS_PARENT_CHANGED"):
                s.release_for(c.ROOT, DEC, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_files_and_the_confirmed_coefficients(tmp_path):
    folder = c.ROOT / "artifacts/stable-run-years/staging-v1/2026H2" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    _, own = bundle.load(folder, active, DEC)
    fixed, trees = release._fixed()
    assert own["model"]["weights"] == {"win": fixed["coefficients"]["win"], "top3": fixed["coefficients"]["place"]}
    assert own["model"]["trees"] == {k: c.file_sha(p) for k, p in trees.items()}
    assert {k: b.num_trees() for k, b in own["boosters"].items()} == {"win": fixed["rounds"]["win"], "top3": fixed["rounds"]["place"]}
    assert record["parent_release_sha"] == c.read(release.STAGED_V42 / "2026H2" / bundle.PARENT_MODEL / "manifest.json")["release_sha"]
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DEC), (active, dt.date(2027, 1, 5))):
        with pytest.raises(ValueError, match="RUN_YEARS_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / bundle.MODEL_FILE).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="RUN_YEARS_BINDING"):
        bundle.load(tmp_path, active, DEC)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_run_years/{n}.py" for n in ("__init__", "bundle")} | set(bundle.deep.CODE) == set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)


# ---------------------------------------------------------------- v45
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v44 morning, a v37 file and the v43 file made from it."""
    base = s.artifact_root(c.ROOT) / DEC.isoformat() / bundle.MODEL
    note = c.seal({"race_id": RID, "carry_record_sha": "e" * 64, "reason": None,
                   "horses": [{"horse_id": h, "win": .1 * (i == 0), "top3": .05 * (i == 0)} for i, h in enumerate(IDS)]}, "past_record_sha")
    forecast = {"race_id": RID, "release_sha": "0" * 64, "post_at": POST, "horses": _horses(), "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "run_years_parent_for", lambda *a, **k: {"model_version": s.RUN_READING_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    _write(base / f"{RID}.json", forecast)
    _write(base / "past" / f"{RID}.json", note)
    _write(base / "applied" / f"{RID}.json", c.seal({"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "under_forecast_sha": "6" * 64,
                                                     "past_record_sha": note["past_record_sha"]}, "applied_sha"))
    common = {"race_id": RID, "race_date": DEC.isoformat(), "post_at": POST, "kept": {"win": 0}}
    v37 = c.seal({**common, "model_version": weight_job.WEIGHT_MODEL, "release_sha": "7" * 64, "parent_forecast_sha": "6" * 64, "horses": _horses(8)}, "forecast_sha")
    v43 = c.seal({**common, "model_version": weight_job.READING_MODEL, "release_sha": "9" * 64, "parent_forecast_sha": "8" * 64, "carry_record_sha": "e" * 64,
                  "weight_forecast_sha": v37["forecast_sha"], "horses": _horses(5)}, "forecast_sha")
    homes = {k: tmp_path / k for k in ("home", "weight_home", "reading_home")}
    for home, v in (("weight_home", v37), ("reading_home", v43)):
        _write(homes[home] / DEC.isoformat() / f"{RID}.json", v)
    folder, half = tmp_path / "release", {"anchor": "2026-07-01", "valid_until": "2027-01-01"}
    parts = ({"model": bundle.MODEL, **half, "release_sha": "0" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.READING_MODEL, **half, "release_sha": "9" * 64, "parent_release_sha": "3" * 64, "weight_model": weight_job.WEIGHT_MODEL,
              "weight_release_sha": "7" * 64})
    _write(folder / "manifest.json", weight_job.manifest(*parts))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", "written": [], "carried": [], "pooled": [], "deepened": [], "waiting": {}}

    monkeypatch.setattr(weight_job.below, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DEC, "v37 bundle", release=folder, clock=lambda: dt.datetime.fromisoformat(f"2026-12-26T{at}:00+09:00"), **homes)

    return SimpleNamespace(cycle=cycle, homes=homes, v37=v37, v43=v43, note=note, seen=seen, parts=parts)


def test_v45_is_v37_plus_the_mornings_own_record_and_is_written_once(weighed):
    assert weighed.cycle()["longer"] == [RID] and weighed.seen == [s.RUN_READING_MODEL]  # v37 to v43 ran over v42
    path = weighed.homes["home"] / DEC.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == bundle.pool.displayed(weighed.v37["horses"], weighed.v43["horses"], weighed.note)[0] != weighed.v43["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["reading_forecast_sha"], made["weight_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v43["forecast_sha"], weighed.v37["forecast_sha"])
    assert weighed.cycle("10:01")["longer"] == [] and path.read_bytes() == raw


def test_v45_refuses_files_of_another_morning_and_a_race_that_started(weighed):
    assert weighed.cycle("15:00")["longer"] == []
    _write(weighed.homes["reading_home"] / DEC.isoformat() / f"{RID}.json",
           c.seal({**{k: v for k, v in weighed.v43.items() if k != "forecast_sha"}, "parent_forecast_sha": "5" * 64}, "forecast_sha"))
    out = weighed.cycle()
    assert out["longer"] == [] and out["waiting"][RID] == "WEIGHT_YEARS_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_YEARS_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v44_the_job_is_todays_v43_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.RUN_READING_MODEL})
    assert "longer" not in weighed.cycle() and weighed.seen == [s.RUN_READING_MODEL] and not weighed.homes["home"].exists()


def test_v45_is_switched_on_only_over_its_own_v44_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-run-years/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    halves = {h: c.read(staged / h / weight_job.MODEL / "manifest.json") for h in weight_release.HALVES}
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": bundle.PARENT_MODEL}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {
        "release_sha": halves["2026H2" if day.year == 2026 else "2027H1"]["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_YEARS_V44"):
        weight_release.activate(staged, report, DEC, home=home, now=NOW)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2026, 12, 23), home=home, now=NOW)
    assert list(weight_release.activate(staged, report, DEC, home=home, now=NOW)) == ["2026-12-26", "2027-01-01"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2026-12-25", "2026-12-26", "2027-06-30", "2027-07-01")]
    assert on == [None, "2026-07-01", "2027-01-01", None]
    assert weight_release.stop(DEC, home=home, now=NOW) == ["2026-07-01", "2027-01-01"]
    assert weight_release.v37.serving(home, DEC) is None
