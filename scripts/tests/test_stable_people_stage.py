"""v50 and v51: v48 and v49 with the jockey and the trainer solved apart from the horse. The solution, publication, routes, refusals.
The values are compared with the confirmation's by `release check`."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_people_stage import bundle, people, release, weight_job, weight_release
from scripts.stable_rollover2027 import chain_extension as chain

DAY, NOW = dt.date(2027, 1, 10), dt.datetime(2027, 1, 6, 3, 0, tzinfo=dt.UTC)
SEVEN, POST = dt.datetime(2027, 1, 10, 7, 35, tzinfo=s.JST), "2027-01-10T15:00:00+09:00"
RID, IDS = "202706010411", [f"20{20100000 + i}" for i in range(8)]


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _horses(win=(.3, .2, .15, .1, .1, .06, .05, .04)):
    return [{"horse_id": h, "horse_number": i + 1, "win_probability": p, "top2_probability": min(.95, 2 * p), "top3_probability": min(.97, 3 * p)}
            for i, (h, p) in enumerate(zip(IDS, win, strict=True))]


def _table(races=30, seed=3):
    """Six of IDS's horses in random races of the last months; the last two horses never ran."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(races):
        for h in rng.permutation(6)[:4]:
            rows.append((pd.Timestamp(DAY) - pd.Timedelta(days=7 + 9 * i), f"R{i:03d}", IDS[h], 1 + i % 2, -float(rng.exponential(.5)), f"J{rng.integers(3)}", f"T{h % 2}"))
    return pd.DataFrame(rows, columns=people.COLUMNS)


def _cards(ids=IDS):
    return pd.DataFrame({"horse_id": ids, "jockey_id": ["J0", "J1", "J2", "J0", "J1", "new", "J2", "?"], "trainer_id": ["T0", "T1"] * 4})


FOUND = {"solved": people.solve(_table(), DAY), "missing": {}, "files": [], "reason": None}
UNDER = {"reason": None, "track_code": 1, "horses": [
    {"horse_id": h, "runs": int(FOUND["solved"]["horse"].runs.get(h, 0)), "ability": a} for h, a in zip(IDS, (.3, .2, -.1, 0., -.2, .1, -.15, -.15), strict=True)]}


# ---------------------------------------------------------------- the solution
def test_the_solution_is_the_weighted_ridge_with_horse_jockey_and_trainer_at_once():
    t, own = _table(), FOUND["solved"]
    d = lambda k: pd.get_dummies(t[k]).astype(float)  # noqa: E731
    horse, race = d("horse_id"), d("race_id").to_numpy()
    x = np.column_stack([horse, horse.mul(t.track_code.eq(1), axis=0), horse.mul(t.track_code.eq(2), axis=0), d("jockey_id"), d("trainer_id"), race])
    w = .5 ** ((pd.Timestamp(DAY) - t.day).dt.days.to_numpy() / 180)
    held = np.r_[np.full(6, .5), np.full(12, 1.), np.full(3, 5.), np.full(2, 1.25), np.zeros(race.shape[1])]
    want = np.linalg.solve((x * w[:, None]).T @ x + np.diag(held), x.T @ (w * t.time_gap))
    np.testing.assert_allclose(own["horse"].loc[horse.columns, ["strength", "turf", "dirt"]].to_numpy().T, want[:18].reshape(3, 6), atol=1e-5)
    np.testing.assert_allclose(own["jockey_id"].sort_index(), want[18:21], atol=1e-5)
    np.testing.assert_allclose(own["trainer_id"].sort_index(), want[21:23], atol=1e-5)


def test_only_the_runs_of_the_window_count_and_their_order_does_not():
    t, own = _table(), FOUND["solved"]
    late, old = (t.iloc[:4].assign(day=pd.Timestamp(DAY) - pd.Timedelta(days=n), race_id=r) for n, r in ((6, "LATE"), (1103, "OLD")))
    again = people.solve(pd.concat([late, t.sample(frac=1, random_state=1), old]), DAY)
    pd.testing.assert_frame_equal(again["horse"], own["horse"])
    assert all(again[k].equals(own[k]) for k in people.PEOPLE)
    for bad in (pd.concat([t, t.iloc[:1]]), t.assign(trainer_id=None)):
        with pytest.raises(c.AutomationNotReady, match="PEOPLE_RUNS"):
            people.solve(bad, DAY)


def test_a_race_is_centred_and_someone_new_adds_nothing():
    note, own, cards = bundle.race_note(FOUND, RID, _cards(), UNDER), FOUND["solved"], _cards()
    horse = own["horse"]
    raw = np.r_[(horse.strength + horse.turf).reindex(IDS[:6]), 0, 0] + sum(own[k].reindex(cards[k]).fillna(0).to_numpy() for k in people.PEOPLE)
    np.testing.assert_allclose([h["people"] for h in note["horses"]], raw - raw.mean(), atol=1e-12)
    assert own["jockey_id"].reindex(["new", "?"]).isna().all() and note["reason"] is None and [h["jockey_id"] for h in note["horses"]] == cards.jockey_id.tolist()
    with pytest.raises(c.AutomationNotReady, match="PEOPLE_RUNS_DIFFER"):  # v48 read other runs
        bundle.race_note(FOUND, RID, cards, {**UNDER, "horses": [{**h, "runs": h["runs"] + 1} for h in UNDER["horses"]]})
    with pytest.raises(c.AutomationNotReady, match="PEOPLE_RUNNERS"):
        bundle.race_note(FOUND, RID, cards.iloc[::-1], UNDER)


def test_v44_moves_by_the_three_terms_as_confirmed_and_v48_is_only_what_stays():
    base, parent, note = _horses(), _horses((.2, .3, .15, .1, .1, .06, .05, .04)), bundle.race_note(FOUND, RID, _cards(), UNDER)
    moved, kept = people.displayed(parent, base, note, bundle.WEIGHTS)
    now, new = (np.array([[h[k] for k in people.HEADS] for h in t]) for t in (base, moved))
    x = np.array([[h["ability"], h["people"]] for h in note["horses"]])
    (a, *b), (k, *d) = bundle.WEIGHTS.values()
    want = now[:, 0] ** (1 + a) * np.exp(x @ b)
    np.testing.assert_allclose(new[:, 0], want / want.sum() * now[:, 0].sum(), rtol=1e-12)
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    for i in (1, 2):
        shift = logit(new[:, i]) - logit(now[:, i]) - k * logit(now[:, 2]) - x @ d
        np.testing.assert_allclose(shift, shift[0], atol=1e-9)
    np.testing.assert_allclose(new.sum(0), now.sum(0), rtol=1e-9)
    assert not kept and [h["horse_number"] for h in moved] == list(range(1, 9))
    tight = [{**h, "top2_probability": h["win_probability"] + 1e-6} for h in base]  # the order would break
    for form, record in ((tight, note), (base, {**note, "reason": "X"}), (base, {**note, "horses": [{**h, "runs": 0} for h in note["horses"]]})):
        assert people.displayed(parent, form, record, bundle.WEIGHTS) == (parent, True)
    with pytest.raises(c.AutomationNotReady, match="PEOPLE_RUNNERS"):
        people.displayed(parent[1:], base[1:], note, bundle.WEIGHTS)


def test_a_reason_of_v48_or_of_this_morning_is_kept_and_never_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path / "forecast")
    monkeypatch.setattr(bundle, "ARCHIVE", tmp_path)
    own = {"runs": _table().drop(columns="trainer_id"), "forecasts": pd.DataFrame(columns=bundle.runs.PREDICTED)}
    found = bundle.sources({"runs_through": "2026-11-08"}, own, _table()[bundle.TRAINERS], DAY, SEVEN)
    assert found["solved"] is None and found["reason"] == "RUN_POOL_COLLECTOR_STOPPED"
    for f, under, reason in ((found, UNDER, found["reason"]), (FOUND, {**UNDER, "reason": "ABILITY_NO_PAST_RUNS"}, "ABILITY_NO_PAST_RUNS")):
        note = bundle.race_note(f, RID, _cards(), under)
        assert note["reason"] == reason and {h["people"] for h in note["horses"]} == {0.0}


def test_every_run_needs_its_trainer_and_later_days_bring_their_own(monkeypatch):
    t = _table()
    old, new = t.loc[t.day <= t.day.max() - pd.Timedelta(days=1)], t.loc[t.day == t.day.max()]
    monkeypatch.setattr(bundle.runs, "recent", lambda *a: (new.drop(columns="trainer_id"), {}, ["file"]))
    own = {"runs": old.drop(columns="trainer_id"), "forecasts": None}
    monkeypatch.setattr(bundle, "finished_trainers", lambda *a: new[bundle.TRAINERS])
    found = bundle.sources({"runs_through": "2026-11-08"}, own, old[bundle.TRAINERS], DAY, SEVEN)
    assert found["reason"] is None and found["solved"]["trainer_id"].sort_index().equals(FOUND["solved"]["trainer_id"].sort_index())
    monkeypatch.setattr(bundle, "finished_trainers", lambda *a: new[bundle.TRAINERS].iloc[1:])
    assert bundle.sources({"runs_through": "2026-11-08"}, own, old[bundle.TRAINERS], DAY, SEVEN)["reason"] == "PEOPLE_TRAINER_MISSING"


# ---------------------------------------------------------------- one morning
@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path / "forecast")
        yield tmp_path / "forecast"


@pytest.fixture
def morning(wired, monkeypatch):
    base = wired / DAY.isoformat()
    raw = c.seal({"kind": "v48"}, "input_sha")
    common = {"race_id": RID, "post_at": POST, "input_as_of": SEVEN.isoformat(), "input_sha": raw["input_sha"]}
    form = c.seal({**common, "model_version": bundle.FORM_MODEL, "release_sha": "1" * 64, "horses": _horses()}, "forecast_sha")
    parent = c.seal({**common, "model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64, "horses": _horses((.2, .3, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    note = c.seal({"race_id": RID, "input_as_of": SEVEN.isoformat(), "release_sha": "2" * 64, **UNDER}, "ability_record_sha")
    _write(base / bundle.FORM_MODEL / f"{RID}.json", form)
    _write(base / bundle.PARENT_MODEL / f"{RID}.json", parent)
    _write(base / bundle.PARENT_MODEL / "inputs" / f"{raw['input_sha']}.json", raw)
    _write(base / bundle.PARENT_MODEL / "ability" / f"{RID}.json", note)
    _write(base / bundle.PARENT_MODEL / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": parent["forecast_sha"], "parent_forecast_sha": form["forecast_sha"], "ability_record_sha": note["ability_record_sha"]}, "applied_sha"))
    monkeypatch.setattr(bundle, "load", lambda *a: ({"parent_release_sha": "2" * 64, "release_sha": "4" * 64, "files": {bundle.TRAINERS_FILE: "6" * 64}}, None))
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "ability_parent_for", lambda *a, **k: {"model_version": bundle.FORM_MODEL, "release_sha": "1" * 64, "parent_release_sha": "0" * 64})
    monkeypatch.setattr(s, "run_years_parent_for", lambda *a, **k: {"model_version": bundle.years.PARENT_MODEL, "release_sha": "0" * 64})
    monkeypatch.setattr(bundle.years.deep, "load", lambda *a: ({"files": {bundle.years.deep.RUNS_FILE: "7" * 64}}, {}))
    source = dict(FOUND)
    monkeypatch.setattr(bundle, "sources", lambda *a: source)
    cards = _cards().assign(race_id=RID).sample(frac=1, random_state=2)

    def publish(at=SEVEN):
        return bundle.publish(c.ROOT, {}, {"model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64, "parent_release_sha": "1" * 64}, DAY, cards, clock=lambda: at)

    return SimpleNamespace(publish=publish, parent=parent, form=form, path=base / bundle.MODEL / f"{RID}.json", source=source, base=base)


def test_v50_is_v44_moved_by_both_records_and_is_written_once(morning):
    assert morning.publish() == 1
    made, raw = c.sealed(c.read(morning.path), "forecast_sha"), morning.path.read_bytes()
    mine = c.sealed(c.read(morning.path.parent / "people" / f"{RID}.json"), "people_record_sha")
    assert made["horses"] == people.displayed(morning.parent["horses"], morning.form["horses"], mine, bundle.WEIGHTS)[0]
    assert made["horses"] not in (morning.parent["horses"], morning.form["horses"])
    applied = c.sealed(c.read(morning.path.parent / "applied" / f"{RID}.json"), "applied_sha")
    assert (applied["parent_forecast_sha"], applied["form_forecast_sha"], applied["people_record_sha"]) == (
        morning.parent["forecast_sha"], morning.form["forecast_sha"], mine["people_record_sha"])
    assert (made["model_version"], made["release_sha"], applied["kept_as_parent"]) == (bundle.MODEL, "4" * 64, False)
    assert morning.publish() == 0 and morning.path.read_bytes() == raw


def test_a_morning_without_the_runs_keeps_v48_and_later_files_change_nothing(morning):
    good = dict(morning.source)
    morning.source.update(solved=None, reason="RUN_POOL_COLLECTOR_STOPPED")
    assert morning.publish(dt.datetime.fromisoformat(POST)) == 0  # the race has started
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]
    morning.path.unlink()
    (morning.path.parent / "applied" / f"{RID}.json").unlink()
    morning.source.update(good)  # the record of the first run stays what it was
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]


def test_a_v44_file_that_v48_was_not_made_from_is_refused(morning):
    _write(morning.base / bundle.FORM_MODEL / f"{RID}.json", c.seal({**{k: v for k, v in morning.form.items() if k != "forecast_sha"}, "horses": _horses()[::-1]}, "forecast_sha"))
    with pytest.raises(c.AutomationNotReady, match="PEOPLE_PARENT_FORECAST"):
        morning.publish()
    assert not morning.path.exists()


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="PEOPLE_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DAY, None, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    assert order[-3:] == (s.RUN_YEARS_MODEL, s.ABILITY_MODEL, s.PEOPLE_MODEL)
    for i in range(len(order)):  # race i is written up to order[i]
        for model in order[:i + 1]:
            _write(s.forecast_path(c.ROOT, DAY, f"2027060101{i:02d}", model=model), {"post_at": POST, "input_as_of": SEVEN.isoformat()})
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    serving, nine = {}, SEVEN.replace(hour=9, minute=0)
    monkeypatch.setattr(s, "release_for", lambda *a, **k: serving)
    for left, model in enumerate(order):
        serving["model_version"] = model
        assert len(bundle.waiting(c.ROOT, DAY, nine)) == left
        assert bundle.retry_cutoff(c.ROOT, DAY, nine, nine) == (SEVEN if left else nine)


def test_the_route_is_v48_without_a_record_and_v50_only_over_the_v48_it_names(wired, monkeypatch):
    parent = {"model_version": s.ABILITY_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-07-01"}
    monkeypatch.setattr(s, "people_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DAY, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2027-01-01", "valid_until": "2027-07-01"}, DAY, NOW)
    _write(s.people_path(c.ROOT, DAY, "active"), active)
    assert s.release_for(c.ROOT, DAY, now=NOW) == active and s.release_for(c.ROOT, DAY - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.RUN_YEARS_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_PEOPLE_PARENT_CHANGED"):
                s.release_for(c.ROOT, DAY, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_and_the_confirmed_weights(tmp_path):
    folder = c.ROOT / "artifacts/stable-people/staging-v1/2027H1" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    assert bundle.load(folder, active, DAY)[0]["rule"]["weights"]["win"] == c.read(folder / bundle.EVIDENCE_FILE)["weights"]["people"][0]
    assert record["parent_release_sha"] == c.read(release.STAGED_V48 / "2027H1" / bundle.PARENT_MODEL / "manifest.json")["release_sha"]
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DAY), (active, dt.date(2027, 7, 1))):
        with pytest.raises(ValueError, match="PEOPLE_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "manifest.json").write_text(json.dumps(c.seal({**{k: v for k, v in record.items() if k != "release_sha"},
                                                              "rule": {**record["rule"], "lag_days": 6}}, "release_sha")))
    with pytest.raises(ValueError, match="PEOPLE_BINDING"):
        bundle.load(tmp_path, c.read(tmp_path / "manifest.json"), DAY)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_people_stage/{n}.py" for n in ("__init__", "people", "bundle")} | set(bundle.below.CODE) == set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)


# ---------------------------------------------------------------- v51
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v50 morning and the v45 and v49 files of the same morning."""
    base = s.artifact_root(c.ROOT) / DAY.isoformat() / bundle.MODEL
    note = c.seal({"race_id": RID, "ability_record_sha": "e" * 64, **bundle.race_note(FOUND, RID, _cards(), UNDER)}, "people_record_sha")
    forecast = {"race_id": RID, "release_sha": "0" * 64, "post_at": POST, "horses": _horses(), "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "people_parent_for", lambda *a, **k: {"model_version": s.ABILITY_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    _write(base / f"{RID}.json", forecast)
    _write(base / "people" / f"{RID}.json", note)
    _write(base / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "form_forecast_sha": "5" * 64, "people_record_sha": note["people_record_sha"]}, "applied_sha"))
    common = {"race_id": RID, "race_date": DAY.isoformat(), "post_at": POST, "kept": {"win": 0}}
    v45 = c.seal({**common, "model_version": weight_job.FORM_MODEL, "parent_forecast_sha": "5" * 64, "horses": _horses((.25, .25, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    v49 = c.seal({**common, "model_version": weight_job.ABILITY_MODEL, "release_sha": "9" * 64, "parent_forecast_sha": "8" * 64, "ability_record_sha": "e" * 64,
                  "years_forecast_sha": v45["forecast_sha"], "horses": _horses((.24, .26, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    homes = {k: tmp_path / k for k in ("home", "ability_home", "years_home")}
    _write(homes["ability_home"] / DAY.isoformat() / f"{RID}.json", v49)
    _write(homes["years_home"] / DAY.isoformat() / f"{RID}.json", v45)
    folder, half = tmp_path / "release", {"anchor": "2027-01-01", "valid_until": "2027-07-01"}
    parts = ({"model": bundle.MODEL, **half, "release_sha": "0" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.ABILITY_MODEL, **half, "release_sha": "9" * 64, "parent_release_sha": "3" * 64, "weight_model": weight_job.WEIGHT_MODEL,
              "weight_release_sha": "7" * 64})
    _write(folder / "manifest.json", weight_job.manifest(*parts))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", "written": [], "carried": [], "pooled": [], "deepened": [], "longer": [], "solved": [], "waiting": {}}

    monkeypatch.setattr(weight_job.below, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DAY, "v37 bundle", release=folder, clock=lambda: dt.datetime.fromisoformat(f"2027-01-10T{at}:00+09:00"), **homes)

    return SimpleNamespace(cycle=cycle, homes=homes, v45=v45, v49=v49, note=note, seen=seen, parts=parts)


def test_v51_is_v45_moved_by_the_mornings_own_record_and_is_written_once(weighed):
    assert weighed.cycle()["apart"] == [RID] and weighed.seen == [s.ABILITY_MODEL]  # v37 to v49 ran over v48
    path = weighed.homes["home"] / DAY.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == people.displayed(weighed.v49["horses"], weighed.v45["horses"], weighed.note, bundle.WEIGHTS)[0] != weighed.v49["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["ability_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v49["forecast_sha"])
    assert weighed.cycle("10:01")["apart"] == [] and path.read_bytes() == raw


@pytest.mark.parametrize(("home", "key"), [("ability_home", "parent_forecast_sha"), ("ability_home", "ability_record_sha"), ("years_home", "parent_forecast_sha")])
def test_v51_refuses_files_of_another_morning_and_a_race_that_started(weighed, home, key):
    assert weighed.cycle("15:00")["apart"] == []
    value = weighed.v49 if home == "ability_home" else weighed.v45
    _write(weighed.homes[home] / DAY.isoformat() / f"{RID}.json", c.seal({**{k: v for k, v in value.items() if k != "forecast_sha"}, key: "4" * 64}, "forecast_sha"))
    out = weighed.cycle()
    assert out["apart"] == [] and out["waiting"][RID] == "WEIGHT_PEOPLE_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_PEOPLE_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v50_the_job_is_todays_v49_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.ABILITY_MODEL})
    assert "apart" not in weighed.cycle() and weighed.seen == [s.ABILITY_MODEL] and not weighed.homes["home"].exists()


def test_v51_is_switched_on_only_over_its_own_v50_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-people/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    DEC, EVE = dt.date(2026, 12, 26), dt.datetime(2026, 12, 24, 3, 0, tzinfo=dt.UTC)
    halves = {h: c.read(staged / h / weight_job.MODEL / "manifest.json") for h in weight_release.HALVES}
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": bundle.PARENT_MODEL}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {
        "release_sha": halves["2026H2" if day.year == 2026 else "2027H1"]["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_PEOPLE_V50"):
        weight_release.activate(staged, report, DEC, home=home, now=EVE)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2026, 12, 24), home=home, now=EVE)
    assert list(weight_release.activate(staged, report, DEC, home=home, now=EVE)) == ["2026-12-26", "2027-01-01"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2026-12-25", "2026-12-26", "2027-06-30", "2027-07-01")]
    assert on == [None, "2026-07-01", "2027-01-01", None]
    assert weight_release.stop(DEC, home=home, now=EVE) == ["2026-07-01", "2027-01-01"]
    assert weight_release.v37.serving(home, DEC) is None
