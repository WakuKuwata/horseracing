"""v46 and v47: v44 and v45 with the winner moved by the night's score. Reading the night, publication, routes, refusals.
The values are compared with the confirmation's by `release check`."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_market_miss import bundle, miss, release, weight_job, weight_release
from scripts.stable_rollover2027 import chain_extension as chain

DAY, NOW = dt.date(2027, 1, 10), dt.datetime(2027, 1, 6, 3, 0, tzinfo=dt.UTC)
SEVEN, POST = dt.datetime(2027, 1, 10, 7, 35, tzinfo=s.JST), "2027-01-10T15:00:00+09:00"
RID, IDS = "202706010411", [f"20{20100000 + i}" for i in range(8)]
F = [.9, -.4, .1, 0., -.2, .3, -.6, .5]


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _horses(win=(.3, .2, .15, .1, .1, .06, .05, .04)):
    return [{"horse_id": h, "horse_number": i + 1, "win_probability": p, "top2_probability": min(.95, 2 * p), "top3_probability": min(.97, 3 * p)}
            for i, (h, p) in enumerate(zip(IDS, win, strict=True))]


@pytest.fixture
def night(tmp_path, monkeypatch):
    """What 242 and 211 leave for one meeting day with one race; `change(**fields)` rewrites the document."""
    live, timed, docs = (tmp_path / n for n in ("live", "timed", "docs"))
    monkeypatch.setattr(miss, "LIVE", live)
    monkeypatch.setattr(miss, "TIMED", timed)
    monkeypatch.setattr(miss, "MANIFESTS", docs)
    monkeypatch.setattr(miss, "COLUMNS_SHA", c.digest(["a", "b"]))
    kyi = timed / DAY.isoformat() / "bundle/KYI270110.txt"
    kyi.parent.mkdir(parents=True)
    kyi.write_bytes(b"".join(f"06271411{i + 1:02d}{h[2:]}".encode() + b"\xb1\r\n" for i, h in enumerate(IDS)))
    _write(timed / DAY.isoformat() / "day.json", {"bundle": {"files": {"KYI": {"file": "bundle/KYI270110.txt", "sha256": c.file_sha(kyi)}}}})
    spec = docs / "limited-eve-v1-2027.json"
    _write(spec, {"version": miss.VERSION, "predict_year": 2027, "features": {"columns": ["a", "b"]}})
    row = {"race_id": RID, "status": "OK", "horses": list(range(1, 9)), "f": F}
    doc = {"version": miss.VERSION, "date": DAY.isoformat(), "predict_year": 2027, "source": "night", "made_at": "2027-01-09T23:41:00+09:00",
           "manifest_sha256": c.file_sha(spec), "inputs": {"KYI": c.file_sha(kyi)}, "races": [row]}

    def change(state=None, **fields):
        _write(live / DAY.isoformat() / "eve.json", {**doc, **fields})
        _write(live / "state.json", {"version": miss.VERSION, "integrity": [], "display": True, **(state or {})})

    change()
    return SimpleNamespace(change=change, row=row, kyi=kyi, live=live, spec=spec)


# ---------------------------------------------------------------- the night's score
def test_the_nights_score_is_read_and_centred(night):
    found = miss.source(DAY, SEVEN)
    note = miss.race_note(found, RID, _horses())
    assert found["reason"] is None and note["reason"] is None and note["made_at"] == "2027-01-09T23:41:00+09:00"
    np.testing.assert_allclose([h["f"] for h in note["horses"]], np.array(F) - np.mean(F), atol=1e-15)
    without = miss.race_note(found, RID, _horses()[1:])  # a horse withdrawn in the morning
    assert abs(sum(h["f"] for h in without["horses"])) < 1e-12 and len(without["horses"]) == 7


@pytest.mark.parametrize("change, reason", [
    ({"state": {"integrity": ["SHA:x"]}}, "MISS_STOPPED"), ({"state": {"display": False}}, "MISS_STOPPED"),
    ({"version": "limited-eve-v2"}, "MISS_OTHER_SCORE"), ({"date": "2027-01-11"}, "MISS_OTHER_SCORE"), ({"manifest_sha256": "0" * 64}, "MISS_OTHER_SCORE"),
    ({"source": "morning"}, "MISS_MADE_TOO_LATE"), ({"made_at": "2027-01-10T07:36:00+09:00"}, "MISS_MADE_TOO_LATE"),
    ({"inputs": {"KYI": "0" * 64}}, "MISS_CARDS_CHANGED"), ({"races": None}, "MISS_UNREADABLE_TypeError"),
])
def test_a_day_that_cannot_be_used_gives_a_reason_and_never_an_error(night, change, reason):
    night.change(**change)
    found = miss.source(DAY, SEVEN)
    assert found["reason"] == reason
    note = miss.race_note(found, RID, _horses())
    assert note["reason"] == reason and miss.displayed(_horses(), note, bundle.WEIGHTS) == (_horses(), True)


def test_a_missing_night_other_columns_and_broken_files_give_a_reason(night, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(miss, "COLUMNS_SHA", c.digest(["a", "c"]))
        assert miss.source(DAY, SEVEN)["reason"] == "MISS_OTHER_SCORE"
    night.kyi.write_bytes(b"x")
    assert miss.source(DAY, SEVEN)["reason"] == "MISS_CARDS_CHANGED"
    (night.live / DAY.isoformat() / "eve.json").write_text("{")
    assert miss.source(DAY, SEVEN)["reason"].startswith("MISS_UNREADABLE")
    (night.live / DAY.isoformat() / "eve.json").unlink()
    assert miss.source(DAY, SEVEN)["reason"] == "MISS_NOT_MADE"


def test_one_race_can_be_left_out_alone(night):
    night.change(races=[{**night.row, "status": "UNAVAILABLE", "reasons": ["ODDS_MISSING"]}])
    assert miss.race_note(miss.source(DAY, SEVEN), RID, _horses())["reason"] == "MISS_ODDS_MISSING"
    night.change(races=[{**night.row, "f": [9., *F[1:]]}])
    assert miss.race_note(miss.source(DAY, SEVEN), RID, _horses())["reason"] == "MISS_OUT_OF_RANGE"
    night.change()
    other = _horses()
    other[2]["horse_id"] = "2020999999"
    assert miss.race_note(miss.source(DAY, SEVEN), RID, other)["reason"] == "MISS_OTHER_RUNNERS"
    assert miss.race_note(miss.source(DAY, SEVEN), "202706010412", _horses())["reason"] == "MISS_RACE_ABSENT"


def test_only_the_winner_moves_the_sum_stays_and_a_broken_order_keeps_the_parent(night):
    parent, note = _horses(), miss.race_note(miss.source(DAY, SEVEN), RID, _horses())
    moved, kept = miss.displayed(parent, note, bundle.WEIGHTS)
    assert not kept and moved[0]["win_probability"] > parent[0]["win_probability"]
    assert all({**a, "win_probability": 0} == {**b, "win_probability": 0} for a, b in zip(moved, parent, strict=True))
    a, b = bundle.WEIGHTS.values()
    want = np.array([h["win_probability"] for h in parent]) ** a * np.exp(b * np.array(F))
    np.testing.assert_allclose([h["win_probability"] for h in moved], want / want.sum() * sum(h["win_probability"] for h in parent), rtol=1e-12)
    parent[0]["top2_probability"] = parent[0]["win_probability"] + 1e-6
    assert miss.displayed(parent, note, bundle.WEIGHTS) == (parent, True)
    with pytest.raises(c.AutomationNotReady, match="MISS_RUNNERS"):
        miss.displayed(parent[1:], note, bundle.WEIGHTS)


# ---------------------------------------------------------------- one morning
@pytest.fixture
def wired(tmp_path, monkeypatch):
    if hasattr(s, "ABILITY_MODEL"):
        pytest.skip("v48 (specs/245) lies over v44: this wiring has to be made again before it can be used")
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path / "forecast")
        yield tmp_path / "forecast"


@pytest.fixture
def morning(wired, night, monkeypatch):
    base = wired / DAY.isoformat()
    raw = c.seal({"kind": "v44"}, "input_sha")
    parent = c.seal({"race_id": RID, "post_at": POST, "input_as_of": SEVEN.isoformat(), "input_sha": raw["input_sha"],
                     "model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64, "horses": _horses()}, "forecast_sha")
    _write(base / bundle.PARENT_MODEL / f"{RID}.json", parent)
    _write(base / bundle.PARENT_MODEL / "inputs" / f"{raw['input_sha']}.json", raw)
    monkeypatch.setattr(bundle, "load", lambda *a: {"parent_release_sha": "2" * 64, "release_sha": "4" * 64})
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)

    def publish(at=SEVEN):
        return bundle.publish(c.ROOT, {}, {"model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64}, DAY, clock=lambda: at)

    return SimpleNamespace(publish=publish, parent=parent, path=base / bundle.MODEL / f"{RID}.json", night=night)


def test_v46_is_v44_moved_by_its_own_record_and_is_written_once(morning):
    assert morning.publish() == 1
    made, raw = c.sealed(c.read(morning.path), "forecast_sha"), morning.path.read_bytes()
    mine = c.sealed(c.read(morning.path.parent / "miss" / f"{RID}.json"), "miss_record_sha")
    assert made["horses"] == miss.displayed(morning.parent["horses"], mine, bundle.WEIGHTS)[0] != morning.parent["horses"]
    applied = c.sealed(c.read(morning.path.parent / "applied" / f"{RID}.json"), "applied_sha")
    assert applied["parent_forecast_sha"] == morning.parent["forecast_sha"] and applied["miss_record_sha"] == mine["miss_record_sha"]
    assert (made["model_version"], made["release_sha"], applied["kept_as_parent"]) == (bundle.MODEL, "4" * 64, False)
    assert morning.publish() == 0 and morning.path.read_bytes() == raw


def test_a_night_without_a_record_keeps_v44_and_later_files_change_nothing(morning):
    path = morning.night.live / DAY.isoformat() / "eve.json"
    path.unlink()
    assert morning.publish(dt.datetime.fromisoformat(POST)) == 0  # the race has started
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]
    morning.path.unlink()
    (morning.path.parent / "applied" / f"{RID}.json").unlink()
    morning.night.change()  # the record of the first run stays what it was
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="MARKET_MISS_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DAY, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    assert order[-2:] == (s.RUN_YEARS_MODEL, s.MARKET_MISS_MODEL)
    for i in range(len(order)):  # race i is written up to order[i]
        for model in order[:i + 1]:
            _write(s.forecast_path(c.ROOT, DAY, f"20270601010{i}", model=model), {"post_at": POST, "input_as_of": SEVEN.isoformat()})
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    serving, nine = {}, SEVEN.replace(hour=9, minute=0)
    monkeypatch.setattr(s, "release_for", lambda *a, **k: serving)
    for left, model in enumerate(order):
        serving["model_version"] = model
        assert len(bundle.waiting(c.ROOT, DAY, nine)) == left
        assert bundle.retry_cutoff(c.ROOT, DAY, nine, nine) == (SEVEN if left else nine)


def test_the_route_is_v44_without_a_record_and_v46_only_over_the_v44_it_names(wired, monkeypatch):
    parent = {"model_version": s.RUN_YEARS_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-07-01"}
    monkeypatch.setattr(s, "market_miss_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DAY, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2027-01-01", "valid_until": "2027-07-01"}, DAY, NOW)
    _write(s.market_miss_path(c.ROOT, DAY, "active"), active)
    assert s.release_for(c.ROOT, DAY, now=NOW) == active and s.release_for(c.ROOT, DAY - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.RUN_READING_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_MARKET_MISS_PARENT_CHANGED"):
                s.release_for(c.ROOT, DAY, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_and_the_confirmed_weights(tmp_path):
    folder = c.ROOT / "artifacts/stable-market-miss/staging-v1/2027H1" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    assert bundle.load(folder, active, DAY)["rule"]["power"] == c.read(folder / bundle.EVIDENCE_FILE)["weights"]["mix"][0]
    assert record["parent_release_sha"] == c.read(release.STAGED_V44 / "2027H1" / bundle.PARENT_MODEL / "manifest.json")["release_sha"]
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DAY), (active, dt.date(2027, 7, 1))):
        with pytest.raises(ValueError, match="MARKET_MISS_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "manifest.json").write_text(json.dumps(c.seal({**{k: v for k, v in record.items() if k != "release_sha"},
                                                              "rule": {**record["rule"], "score": .5}}, "release_sha")))
    with pytest.raises(ValueError, match="MARKET_MISS_BINDING"):
        bundle.load(tmp_path, c.read(tmp_path / "manifest.json"), DAY)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_market_miss/{n}.py" for n in ("__init__", "miss", "bundle")} | set(bundle.years.CODE) == set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)


# ---------------------------------------------------------------- v47
@pytest.fixture
def weighed(wired, night, tmp_path, monkeypatch):
    """One race with a v46 morning and the v45 file of the same morning."""
    base = s.artifact_root(c.ROOT) / DAY.isoformat() / bundle.MODEL
    note = c.seal({"race_id": RID, **miss.race_note(miss.source(DAY, SEVEN), RID, _horses())}, "miss_record_sha")
    forecast = {"race_id": RID, "release_sha": "0" * 64, "post_at": POST, "horses": _horses(), "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "market_miss_parent_for", lambda *a, **k: {"model_version": s.RUN_YEARS_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    _write(base / f"{RID}.json", forecast)
    _write(base / "miss" / f"{RID}.json", note)
    _write(base / "applied" / f"{RID}.json", c.seal({"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "miss_record_sha": note["miss_record_sha"]}, "applied_sha"))
    v45 = c.seal({"race_id": RID, "race_date": DAY.isoformat(), "post_at": POST, "kept": {"win": 0}, "model_version": weight_job.YEARS_MODEL, "release_sha": "9" * 64,
                  "parent_forecast_sha": "8" * 64, "horses": _horses((.25, .25, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    homes = {k: tmp_path / k for k in ("home", "years_home")}
    _write(homes["years_home"] / DAY.isoformat() / f"{RID}.json", v45)
    folder, half = tmp_path / "release", {"anchor": "2027-01-01", "valid_until": "2027-07-01"}
    parts = ({"model": bundle.MODEL, **half, "release_sha": "0" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.YEARS_MODEL, **half, "release_sha": "9" * 64, "parent_release_sha": "3" * 64, "weight_model": weight_job.WEIGHT_MODEL,
              "weight_release_sha": "7" * 64})
    _write(folder / "manifest.json", weight_job.manifest(*parts))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", "written": [], "carried": [], "pooled": [], "deepened": [], "longer": [], "waiting": {}}

    monkeypatch.setattr(weight_job.below, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DAY, "v37 bundle", release=folder, clock=lambda: dt.datetime.fromisoformat(f"2027-01-10T{at}:00+09:00"), **homes)

    return SimpleNamespace(cycle=cycle, homes=homes, v45=v45, note=note, seen=seen, parts=parts)


def test_v47_is_v45_plus_the_mornings_own_record_and_is_written_once(weighed):
    assert weighed.cycle()["missed"] == [RID] and weighed.seen == [s.RUN_YEARS_MODEL]  # v37 to v45 ran over v44
    path = weighed.homes["home"] / DAY.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == miss.displayed(weighed.v45["horses"], weighed.note, bundle.WEIGHTS)[0] != weighed.v45["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["years_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v45["forecast_sha"])
    assert weighed.cycle("10:01")["missed"] == [] and path.read_bytes() == raw


def test_v47_refuses_files_of_another_morning_and_a_race_that_started(weighed):
    assert weighed.cycle("15:00")["missed"] == []
    _write(weighed.homes["years_home"] / DAY.isoformat() / f"{RID}.json",
           c.seal({**{k: v for k, v in weighed.v45.items() if k != "forecast_sha"}, "parent_forecast_sha": "5" * 64}, "forecast_sha"))
    out = weighed.cycle()
    assert out["missed"] == [] and out["waiting"][RID] == "WEIGHT_MISS_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_MISS_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v46_the_job_is_todays_v45_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.RUN_YEARS_MODEL})
    assert "missed" not in weighed.cycle() and weighed.seen == [s.RUN_YEARS_MODEL] and not weighed.homes["home"].exists()


def test_v47_is_switched_on_only_over_its_own_v46_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-market-miss/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    own = c.read(staged / "2027H1" / weight_job.MODEL / "manifest.json")
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": bundle.PARENT_MODEL}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {"release_sha": own["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_MISS_V46"):
        weight_release.activate(staged, report, DAY, home=home, now=NOW)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2027, 1, 6), home=home, now=NOW)
    assert list(weight_release.activate(staged, report, DAY, home=home, now=NOW)) == ["2027-01-10"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2027-01-09", "2027-01-10", "2027-06-30", "2027-07-01")]
    assert on == [None, "2027-01-01", "2027-01-01", None]
    assert weight_release.stop(DAY, home=home, now=NOW) == ["2027-01-01"]
    assert weight_release.v37.serving(home, DAY) is None
