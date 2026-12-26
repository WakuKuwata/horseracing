"""v58 and v59: v56 and v57 with the three probabilities moved by the night's score. The form, publication, routes, refusals.
Reading the night's record is tested with specs/243 (test_stable_market_miss); the values are compared with the confirmation's by `release check`."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_market_miss import miss
from scripts.stable_miss_heads import bundle, heads, release, weight_job, weight_release
from scripts.stable_rollover2027 import chain_extension as chain

DAY, NOW = dt.date(2027, 1, 10), dt.datetime(2027, 1, 6, 3, 0, tzinfo=dt.UTC)
SEVEN, POST = dt.datetime(2027, 1, 10, 7, 35, tzinfo=s.JST), "2027-01-10T15:00:00+09:00"
RID, IDS = "202706010411", [f"20{20100000 + i}" for i in range(8)]
WIN, OTHER = (.3, .2, .15, .1, .1, .06, .05, .04), (.2, .3, .15, .1, .1, .06, .05, .04)
SCORES = [(.3, .4), (.2, -.1), (-.1, .2), (0., 0.), (-.2, -.3), (.1, .1), (-.15, -.2), (-.15, -.1)]
F = [.9, -.4, .1, 0., -.2, .3, -.6, .5]
CENTRED = [v - sum(F) / 8 for v in F]
MIX, NET = [.9, .5, -.1, -.2, -.3, -.2, -.3, -.3], [.7, .9, .3, -.2, .1, -.6, -.5, -.7]


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _horses(win=WIN):
    return [{"horse_id": h, "horse_number": i + 1, "win_probability": p, "top2_probability": min(.95, 2 * p), "top3_probability": min(.97, 3 * p)}
            for i, (h, p) in enumerate(zip(IDS, win, strict=True))]


def _people(ran=3, reason=None):
    x = SCORES if ran else [(0., 0.)] * 8
    return {"reason": reason, "horses": [{"horse_id": h, "runs": ran, "ability": a, "people": p} for h, (a, p) in zip(IDS, x, strict=True)]}


def _missed(f=CENTRED, reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, "f": v} for h, v in zip(IDS, f, strict=True)]}


def _mixed(reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, "mix": v} for h, v in zip(IDS, MIX, strict=True)]}


def _own(reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, "runs": [], "net": v} for h, v in zip(IDS, NET, strict=True)]}


FOUND = {"reason": None, "made_at": "2027-01-09T23:41:00+09:00", "files": {"eve": "a" * 64},
         "races": {RID: {i + 1: (h[-8:], v) for i, (h, v) in enumerate(zip(IDS, F, strict=True))}}}
NOTHING = {"reason": "MISS_NOT_MADE", "files": {}, "races": {}}


# ---------------------------------------------------------------- the form
@pytest.mark.parametrize("form", ["net", "runs", "alone"])
def test_v44_moves_by_every_term_as_confirmed_and_v56_is_only_what_stays(form):
    base, parent, people = _horses(), _horses(OTHER), _people(0, heads.NO_RUNS) if form == "alone" else _people()
    mix = _mixed(None if form == "net" else "MIX_NOT_MADE")  # without a run it does not matter whether the old models are there
    assert heads.choice(people, mix, _own(), _missed()) == (form, None)
    moved, kept = heads.displayed(parent, base, people, mix, _own(), _missed(), bundle.WEIGHTS)
    now, new = (np.array([[h[k] for k in heads.HEADS] for h in t]) for t in (base, moved))
    x = {"net": np.column_stack([SCORES, CENTRED, MIX, NET]), "runs": np.column_stack([SCORES, CENTRED]), "alone": np.array(CENTRED)[:, None]}[form]
    w = bundle.WEIGHTS[form]
    (a, *b), (k, *d) = w["win"], w["top3"]
    want = now[:, 0] ** (1 + a) * np.exp(x @ b)
    np.testing.assert_allclose(new[:, 0], want / want.sum() * now[:, 0].sum(), rtol=1e-12)
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    for i in (1, 2):
        shift = logit(new[:, i]) - logit(now[:, i]) - k * logit(now[:, 2]) - x @ d
        np.testing.assert_allclose(shift, shift[0], atol=1e-9)
    np.testing.assert_allclose(new.sum(0), now.sum(0), rtol=1e-9)
    assert not kept and [h["horse_number"] for h in moved] == list(range(1, 9))


def test_a_race_without_the_score_the_runs_the_net_or_the_order_stays_v56():
    base, parent = _horses(), _horses(OTHER)
    tight = [{**h, "top2_probability": h["win_probability"] + 1e-6} for h in base]
    for form, people, own, mine, why in (
            (base, _people(), _own(), _missed(reason="MISS_NOT_MADE"), "MISS_NOT_MADE"), (base, _people(0, "RUN_POOL_COLLECTOR_STOPPED"), _own(), _missed(), "RUN_POOL_COLLECTOR_STOPPED"),
            (base, _people(), _own("X"), _missed(), "X"), (tight, _people(), _own(), _missed(), None)):
        assert heads.displayed(parent, form, people, _mixed(), own, mine, bundle.WEIGHTS) == (parent, True)
        assert heads.choice(people, _mixed(), own, mine)[1] == why
    with pytest.raises(c.AutomationNotReady, match="MISS_HEADS_RUNNERS"):
        heads.displayed(parent, base, _people(), _mixed(), {"reason": None, "horses": _own()["horses"][::-1]}, _missed(), bundle.WEIGHTS)


# ---------------------------------------------------------------- one morning
@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path / "forecast")
        yield tmp_path / "forecast"


@pytest.fixture
def morning(wired, monkeypatch):
    base = wired / DAY.isoformat()
    raw, at = c.seal({"kind": "v56"}, "input_sha"), {"race_id": RID, "input_as_of": SEVEN.isoformat()}
    common = {**at, "post_at": POST, "input_sha": raw["input_sha"]}
    form = c.seal({**common, "model_version": bundle.FORM_MODEL, "release_sha": "1" * 64, "horses": _horses()}, "forecast_sha")
    parent = c.seal({**common, "model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64, "horses": _horses(OTHER)}, "forecast_sha")
    note = c.seal({**at, **_people()}, "people_record_sha")
    mix = c.seal({**at, "people_record_sha": note["people_record_sha"], **_mixed()}, "mix_record_sha")
    own = c.seal({**at, "release_sha": "2" * 64, "mix_record_sha": mix["mix_record_sha"], **_own()}, "net_record_sha")
    for model, part, value in ((bundle.FORM_MODEL, "", form), (bundle.PARENT_MODEL, "", parent), (bundle.PEOPLE_MODEL, "people", note),
                               (bundle.MIX_MODEL, "mix", mix), (bundle.PARENT_MODEL, "net", own)):
        _write(base / model / part / f"{RID}.json", value)
    _write(base / bundle.PARENT_MODEL / "inputs" / f"{raw['input_sha']}.json", raw)
    _write(base / bundle.PARENT_MODEL / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": parent["forecast_sha"], "form_forecast_sha": form["forecast_sha"], "net_record_sha": own["net_record_sha"]}, "applied_sha"))
    monkeypatch.setattr(bundle, "load", lambda *a: {"parent_release_sha": "2" * 64, "release_sha": "4" * 64})
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    found = dict(FOUND)
    monkeypatch.setattr(miss, "source", lambda *a: found)

    def publish(at=SEVEN):
        return bundle.publish(c.ROOT, {}, {"model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64}, DAY, clock=lambda: at)

    return SimpleNamespace(publish=publish, parent=parent, form=form, note=note, mix=mix, own=own, path=base / bundle.MODEL / f"{RID}.json", found=found, base=base)


def test_v58_is_v44_moved_by_the_records_below_and_its_own_and_is_written_once(morning):
    assert morning.publish() == 1
    made, raw = c.sealed(c.read(morning.path), "forecast_sha"), morning.path.read_bytes()
    mine = c.sealed(c.read(morning.path.parent / "miss" / f"{RID}.json"), "miss_record_sha")
    np.testing.assert_allclose([h["f"] for h in mine["horses"]], CENTRED, atol=1e-15)
    assert made["horses"] == heads.displayed(morning.parent["horses"], morning.form["horses"], morning.note, morning.mix, morning.own, mine, bundle.WEIGHTS)[0]
    assert made["horses"] not in (morning.parent["horses"], morning.form["horses"])
    applied = c.sealed(c.read(morning.path.parent / "applied" / f"{RID}.json"), "applied_sha")
    assert (applied["parent_forecast_sha"], applied["form_forecast_sha"], applied["miss_record_sha"]) == (
        morning.parent["forecast_sha"], morning.form["forecast_sha"], mine["miss_record_sha"])
    assert (made["model_version"], made["release_sha"], applied["kept_as_parent"], applied["form"], applied["reason"]) == (bundle.MODEL, "4" * 64, False, "net", None)
    assert morning.publish() == 0 and morning.path.read_bytes() == raw


def test_a_night_without_a_record_keeps_v56_and_later_files_change_nothing(morning):
    good = dict(morning.found)
    morning.found.update(NOTHING)
    assert morning.publish(dt.datetime.fromisoformat(POST)) == 0  # the race has started
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]
    assert c.read(morning.path.parent / "applied" / f"{RID}.json")["reason"] == "MISS_NOT_MADE"
    morning.path.unlink()
    (morning.path.parent / "applied" / f"{RID}.json").unlink()
    morning.found.update(good)  # the record of the first run stays what it was
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]


@pytest.mark.parametrize("part", ["form", "note", "mix", "own"])
def test_files_that_v56_was_not_made_from_are_refused(morning, part):
    model, folder, key = {"form": (bundle.FORM_MODEL, "", "forecast_sha"), "note": (bundle.PEOPLE_MODEL, "people", "people_record_sha"),
                          "mix": (bundle.MIX_MODEL, "mix", "mix_record_sha"), "own": (bundle.PARENT_MODEL, "net", "net_record_sha")}[part]
    _write(morning.base / model / folder / f"{RID}.json", c.seal({**{k: v for k, v in getattr(morning, part).items() if k != key}, "x": 1}, key))
    with pytest.raises(c.AutomationNotReady, match="MISS_HEADS_PARENT_FORECAST"):
        morning.publish()
    assert not morning.path.exists()


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="MISS_HEADS_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DAY, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    assert order[-3:] == (s.OLD_MIX_MODEL, s.RACE_NET_MODEL, s.MISS_HEADS_MODEL)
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


def test_what_this_very_run_wrote_is_asked_about_at_the_moment_of_asking():
    """2026-12-26 (specs/253): v33, written milliseconds before in the same run, was refused because the run's starting time was used."""
    added = [x for x in release.PATCH.read_text().splitlines() if x.startswith("+") and "waiting(" in x]
    assert len(added) == 1 and "miss_heads.waiting(ROOT, day, clock())" in added[0]
    assert ("december", "2026-12-20", "moving") in release.REQUIRED  # and the replay that can see it


def test_a_shifted_day_reads_only_the_formal_results_that_had_come_by_then(monkeypatch):
    member = lambda at: SimpleNamespace(available_at=at)  # noqa: E731
    before, after = member("2026-12-19T22:34:24+00:00"), member("2026-12-25T22:33:52+00:00")
    monkeypatch.setattr(release.history_sources, "formal_source_receipts", lambda *a, **k: iter([before, after]))
    with release._as_kept():
        assert list(release.history_sources.formal_source_receipts()) == [before]
    assert list(release.history_sources.formal_source_receipts()) == [before, after]


def test_the_route_is_v56_without_a_record_and_v58_only_over_the_v56_it_names(wired, monkeypatch):
    parent = {"model_version": s.RACE_NET_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-07-01"}
    monkeypatch.setattr(s, "miss_heads_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DAY, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2027-01-01", "valid_until": "2027-07-01"}, DAY, NOW)
    _write(s.miss_heads_path(c.ROOT, DAY, "active"), active)
    assert s.release_for(c.ROOT, DAY, now=NOW) == active and s.release_for(c.ROOT, DAY - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.OLD_MIX_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_MISS_HEADS_PARENT_CHANGED"):
                s.release_for(c.ROOT, DAY, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_and_the_confirmed_weights(tmp_path):
    folder = c.ROOT / "artifacts/stable-miss-heads/staging-v2/2027H1" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    assert bundle.load(folder, active, DAY)["rule"]["weights"]["net"]["win"] == c.read(folder / bundle.EVIDENCE_FILE)["weights"]["f_net"][0]
    assert record["parent_release_sha"] == c.read(release.STAGED_V56 / "2027H1" / bundle.PARENT_MODEL / "manifest.json")["release_sha"]
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DAY), (active, dt.date(2027, 7, 1))):
        with pytest.raises(ValueError, match="MISS_HEADS_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "manifest.json").write_text(json.dumps(c.seal({**{k: v for k, v in record.items() if k != "release_sha"},
                                                              "rule": {**record["rule"], "limit": 9.}}, "release_sha")))
    with pytest.raises(ValueError, match="MISS_HEADS_BINDING"):
        bundle.load(tmp_path, c.read(tmp_path / "manifest.json"), DAY)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    own = {f"scripts/stable_miss_heads/{n}.py" for n in ("__init__", "heads", "bundle")} | {f"scripts/stable_market_miss/{n}.py" for n in ("__init__", "miss")}
    assert own | set(bundle.below.CODE) == set(bundle.CODE) and len(set(bundle.CODE)) == len(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)
    assert set(weight_job.below.CODE) < set(weight_job.CODE)


# ---------------------------------------------------------------- v59
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v58 morning and the v45 and v57 files of the same morning."""
    folder = s.artifact_root(c.ROOT) / DAY.isoformat()
    base = folder / bundle.MODEL
    people = c.seal({"race_id": RID, **_people()}, "people_record_sha")
    mix = c.seal({"race_id": RID, "people_record_sha": people["people_record_sha"], **_mixed()}, "mix_record_sha")
    own = c.seal({"race_id": RID, "mix_record_sha": mix["mix_record_sha"], **_own()}, "net_record_sha")
    note = c.seal({"race_id": RID, "net_record_sha": own["net_record_sha"], **miss.race_note(FOUND, RID, _horses())}, "miss_record_sha")
    forecast = {"race_id": RID, "release_sha": "0" * 64, "post_at": POST, "horses": _horses(), "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "miss_heads_parent_for", lambda *a, **k: {"model_version": s.RACE_NET_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    _write(base / f"{RID}.json", forecast)
    _write(base / "miss" / f"{RID}.json", note)
    _write(folder / bundle.PARENT_MODEL / "net" / f"{RID}.json", own)
    _write(folder / bundle.MIX_MODEL / "mix" / f"{RID}.json", mix)
    _write(folder / bundle.PEOPLE_MODEL / "people" / f"{RID}.json", people)
    _write(base / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "form_forecast_sha": "5" * 64, "miss_record_sha": note["miss_record_sha"]}, "applied_sha"))
    common = {"race_id": RID, "race_date": DAY.isoformat(), "post_at": POST, "kept": {"win": 0}}
    v45 = c.seal({**common, "model_version": weight_job.FORM_MODEL, "parent_forecast_sha": "5" * 64, "horses": _horses((.25, .25, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    v57 = c.seal({**common, "model_version": weight_job.NET_MODEL, "release_sha": "9" * 64, "parent_forecast_sha": "8" * 64, "people_record_sha": people["people_record_sha"],
                  "mix_record_sha": mix["mix_record_sha"], "net_record_sha": own["net_record_sha"], "years_forecast_sha": v45["forecast_sha"], "horses": _horses((.24, .26, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    homes = {k: tmp_path / k for k in ("home", "net_home", "years_home")}
    _write(homes["net_home"] / DAY.isoformat() / f"{RID}.json", v57)
    _write(homes["years_home"] / DAY.isoformat() / f"{RID}.json", v45)
    where, half = tmp_path / "release", {"anchor": "2027-01-01", "valid_until": "2027-07-01"}
    parts = ({"model": bundle.MODEL, **half, "release_sha": "0" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.NET_MODEL, **half, "release_sha": "9" * 64, "parent_release_sha": "3" * 64, "weight_model": weight_job.WEIGHT_MODEL,
              "weight_release_sha": "7" * 64})
    _write(where / "manifest.json", weight_job.manifest(*parts))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", **{k: [] for k in ("written", "carried", "pooled", "deepened", "longer", "solved", "apart", "mixed", "netted")}, "waiting": {}}

    monkeypatch.setattr(weight_job.below, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DAY, "v37 bundle", release=where, clock=lambda: dt.datetime.fromisoformat(f"2027-01-10T{at}:00+09:00"), **homes)

    return SimpleNamespace(cycle=cycle, homes=homes, v45=v45, v57=v57, note=note, own=own, mix=mix, people=people, seen=seen, parts=parts)


def test_v59_is_v45_moved_by_the_mornings_own_records_and_is_written_once(weighed):
    assert weighed.cycle()["missed"] == [RID] and weighed.seen == [s.RACE_NET_MODEL]  # v37 to v57 ran over v56
    path = weighed.homes["home"] / DAY.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == heads.displayed(weighed.v57["horses"], weighed.v45["horses"], weighed.people, weighed.mix, weighed.own, weighed.note, bundle.WEIGHTS)[0] != weighed.v57["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["net_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v57["forecast_sha"])
    assert weighed.cycle("10:01")["missed"] == [] and path.read_bytes() == raw


@pytest.mark.parametrize(("home", "key"), [("net_home", "parent_forecast_sha"), ("net_home", "people_record_sha"), ("net_home", "mix_record_sha"), ("net_home", "net_record_sha"), ("years_home", "parent_forecast_sha")])
def test_v59_refuses_files_of_another_morning_and_a_race_that_started(weighed, home, key):
    assert weighed.cycle("15:00")["missed"] == []
    value = weighed.v57 if home == "net_home" else weighed.v45
    _write(weighed.homes[home] / DAY.isoformat() / f"{RID}.json", c.seal({**{k: v for k, v in value.items() if k != "forecast_sha"}, key: "4" * 64}, "forecast_sha"))
    out = weighed.cycle()
    assert out["missed"] == [] and out["waiting"][RID] == "WEIGHT_MISS_HEADS_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_MISS_HEADS_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v58_the_job_is_todays_v57_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.RACE_NET_MODEL})
    assert "missed" not in weighed.cycle() and weighed.seen == [s.RACE_NET_MODEL] and not weighed.homes["home"].exists()


def test_v59_is_switched_on_only_over_its_own_v58_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-miss-heads/weight-staging-v2"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    own = c.read(staged / "2027H1" / weight_job.MODEL / "manifest.json")
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": bundle.PARENT_MODEL}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {"release_sha": own["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_MISS_HEADS_V58"):
        weight_release.activate(staged, report, DAY, home=home, now=NOW)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2027, 1, 6), home=home, now=NOW)
    assert list(weight_release.activate(staged, report, DAY, home=home, now=NOW)) == ["2027-01-10"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2027-01-09", "2027-01-10", "2027-06-30", "2027-07-01")]
    assert on == [None, "2027-01-01", "2027-01-01", None]
    assert weight_release.stop(DAY, home=home, now=NOW) == ["2027-01-01"]
    assert weight_release.v37.serving(home, DAY) is None
