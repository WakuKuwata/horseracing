"""v56 and v57: v54 and v55 with the three probabilities moved by a small neural net over the race and the past runs. The columns, the runs, the net,
the form, publication, routes, refusals. The scores and values are compared with the confirmation's by `release check-scores` and `release check`."""

import datetime as dt
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import race_net as study
from scripts.stable_race_net import bundle, net, release, weight_job, weight_release
from scripts.stable_rollover2027 import chain_extension as chain

DAY, NOW = dt.date(2027, 1, 10), dt.datetime(2027, 1, 6, 3, 0, tzinfo=dt.UTC)
SEVEN, POST = dt.datetime(2027, 1, 10, 7, 35, tzinfo=s.JST), "2027-01-10T15:00:00+09:00"
RID, IDS = "202706010411", [f"20{20100000 + i}" for i in range(8)]
WIN, OTHER = (.3, .2, .15, .1, .1, .06, .05, .04), (.2, .3, .15, .1, .1, .06, .05, .04)
SCORES = [(.3, .4), (.2, -.1), (-.1, .2), (0., 0.), (-.2, -.3), (.1, .1), (-.15, -.2), (-.15, -.1)]
MIX, NET = [.9, .5, -.1, -.2, -.3, -.2, -.3, -.3], [.7, .9, .3, -.2, .1, -.6, -.5, -.7]
RNG = np.random.default_rng(3)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _horses(win=WIN):
    return [{"horse_id": h, "horse_number": i + 1, "win_probability": p, "top2_probability": min(.95, 2 * p), "top3_probability": min(.97, 3 * p)}
            for i, (h, p) in enumerate(zip(IDS, win, strict=True))]


def _people(ran=3, reason=None):
    x = SCORES if ran else [(0., 0.)] * 8
    return {"reason": reason, "horses": [{"horse_id": h, "runs": ran, "ability": a, "people": p} for h, (a, p) in zip(IDS, x, strict=True)]}


def _mixed(reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, "mix": v} for h, v in zip(IDS, MIX, strict=True)]}


def _own(reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, "runs": [], "net": v} for h, v in zip(IDS, NET, strict=True)]}


# ---------------------------------------------------------------- the columns and the net
SPEC = {"columns": ["distance", "idm", "track_code", "sex_code", "venue_code", "joken_code", "grade_code"], "numbers": ["distance", "idm"], "kinds": [["track_code", ["2", "1"]], ["sex_code", ["1", "2", "?"]]],
        "scale": {"columns": [["scale", [1800., 400.]], ["rank", np.linspace(20, 80, 21).tolist()]], "missing": [1]}, "nets": {}}
SMALL = {"run": 5, "heads": 2, "horse": 6, "race": 4, "drop_in": 0., "drop": 0.}


def _rows(n=8):
    return pd.DataFrame({"race_id": RID, "horse_id": IDS[:n], "distance": 1800, "idm": [55., None, 61., 48., 70., 33., 90., 52.][:n],
                         "track_code": 1, "sex_code": pd.array(["1", "2", None, "1", "1", "2", "1", "1"][:n], dtype="string"),
                         "venue_code": "06", "joken_code": "A3", "grade_code": "5"})


def test_the_columns_are_read_as_the_study_read_them():
    rows = _rows()
    x = net.columns(rows, SPEC)
    raw = np.column_stack([rows.distance, rows.idm]).astype("float32")
    flags = np.column_stack([(study.text(rows, k) == v).to_numpy("float32") for k, some in SPEC["kinds"] for v in some])
    np.testing.assert_array_equal(x, study.read(raw, flags, np.array([0]), SPEC["scale"]))
    assert x.dtype == np.float32 and x[1, 4] == 1 and x[2, -1] == 1 and x[:, 6].all()  # no IDM; no sex; turf
    assert net.unseen(rows.assign(sex_code="01"), SPEC["kinds"])["sex_code"] == 1 and net.unseen(rows, SPEC["kinds"]) == {"track_code": 0, "sex_code": 0}


def test_the_net_is_the_studys_net_race_by_race_and_the_score_is_the_centred_mean():
    x, r = RNG.normal(size=(8, 9)).astype("float32"), RNG.normal(size=(8, 8, 7)).astype("float32")
    there = (RNG.random((8, 8)) > .4).astype("float32")
    there[2] = 0
    made = [study.Net(9, 7, seed, SMALL) for seed in (1, 2, 3)]
    own = [net.forward(m.w, x, r, there) for m in made]
    for m, v in zip(made, own, strict=True):
        np.testing.assert_allclose(v, m.forward(x, r, there, np.array([0]), np.array([8]))[0], rtol=1e-5, atol=1e-6)
    got = net.score([m.w for m in made], x, r, there)
    np.testing.assert_allclose(got, np.mean(own, 0) - np.mean(own), atol=1e-6)
    order = RNG.permutation(8)
    np.testing.assert_allclose(net.score([m.w for m in made], x[order], r[order], there[order]), got[order], atol=1e-6)


def _past():
    reading = net.reading
    n, own = 11, {IDS[0]: 8, IDS[3]: 3}
    t = pd.DataFrame({"horse_id": [h for h, k in own.items() for _ in range(k)], "day": [pd.Timestamp("2026-12-20") - pd.Timedelta(days=30 * i) for k in own.values() for i in range(k)],
                      "race_id": "202606050811", "jockey_id": "j1", "track_code": 1, "distance": 1600., "level": 50., "n": 16, "trouble": 0.})
    items = pd.DataFrame(RNG.normal(size=(n, len(reading.ITEMS))), columns=reading.ITEMS)
    items.iloc[4, 5] = np.nan
    return pd.concat([t, items], axis=1), {k: {"off": 0., "unit": 1., "mean": .1, "sd": 2.} for k in reading.ITEMS}


def test_the_runs_are_laid_out_newest_first_with_nothing_where_there_is_none():
    past, scale = _past()
    race = {"track_code": 1, "distance": 1800., "venue": "06", "level": 52., "size": 8}
    r, there, days = net.tensor(pd.DataFrame({"horse_id": IDS, "jockey_id": "j1"}), race, DAY, past, scale)
    k = len(net.reading.ITEMS)
    assert r.shape == (8, 8, net.ITEMS) and there.sum(1).tolist() == [8, 0, 0, 3, 0, 0, 0, 0] and [len(d) for d in days] == [8, 0, 0, 3, 0, 0, 0, 0]
    assert (r[there == 0] == 0).all() and r[0, 4, 5] == 0 and np.isfinite(r).all()
    np.testing.assert_allclose(r[3, 1, :k], (past.loc[9, net.reading.ITEMS].astype(float) - .1) / 2, rtol=1e-6)
    np.testing.assert_allclose(r[3, 0, -5:], [math.log(1800 / 1600), .5, 1, -2, -1 / 3], rtol=1e-6)
    with pytest.raises(ValueError, match="TOO_NEW"):
        net.tensor(pd.DataFrame({"horse_id": IDS, "jockey_id": "j1"}), race, dt.date(2026, 12, 25), past, scale)


# ---------------------------------------------------------------- the form
def test_v44_moves_by_every_term_as_confirmed_and_v54_is_only_what_stays():
    base, parent = _horses(), _horses(OTHER)
    moved, kept = net.displayed(parent, base, _people(), _mixed(), _own(), bundle.WEIGHTS)
    now, new = (np.array([[h[k] for k in net.HEADS] for h in t]) for t in (base, moved))
    x = np.column_stack([SCORES, MIX, NET])
    (a, *b), (k, *d) = bundle.WEIGHTS["win"], bundle.WEIGHTS["top3"]
    want = now[:, 0] ** (1 + a) * np.exp(x @ b)
    np.testing.assert_allclose(new[:, 0], want / want.sum() * now[:, 0].sum(), rtol=1e-12)
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    for i in (1, 2):
        shift = logit(new[:, i]) - logit(now[:, i]) - k * logit(now[:, 2]) - x @ d
        np.testing.assert_allclose(shift, shift[0], atol=1e-9)
    np.testing.assert_allclose(new.sum(0), now.sum(0), rtol=1e-9)
    assert not kept and [h["horse_number"] for h in moved] == list(range(1, 9))


def test_a_race_that_v54_could_not_move_without_runs_or_out_of_order_stays_v54():
    base, parent = _horses(), _horses(OTHER)
    tight = [{**h, "top2_probability": h["win_probability"] + 1e-6} for h in base]
    for form, people, mix, own in ((base, _people(), _mixed("MIX_NOT_MADE"), _own()), (base, _people(0, "ABILITY_NO_PAST_RUNS"), _mixed(), _own()),
                                   (base, _people(), _mixed(), _own("NO_RUNS")), (tight, _people(), _mixed(), _own())):
        assert net.displayed(parent, form, people, mix, own, bundle.WEIGHTS) == (parent, True)
    assert net.reason(_people(0, "X"), _mixed(), _own()) == "X" and net.reason(_people(), _mixed("Y"), _own("Z")) == "Z"
    with pytest.raises(c.AutomationNotReady, match="RACE_NET_RUNNERS"):
        net.displayed(parent, base, _people(), _mixed(), {"reason": None, "horses": _own()["horses"][::-1]}, bundle.WEIGHTS)


# ---------------------------------------------------------------- one morning
@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path / "forecast")
        yield tmp_path / "forecast"


@pytest.fixture
def morning(wired, monkeypatch):
    base = wired / DAY.isoformat()
    raw, at = c.seal({"kind": "v54"}, "input_sha"), {"race_id": RID, "input_as_of": SEVEN.isoformat()}
    common = {**at, "post_at": POST, "input_sha": raw["input_sha"]}
    form = c.seal({**common, "model_version": bundle.FORM_MODEL, "release_sha": "1" * 64, "horses": _horses()}, "forecast_sha")
    parent = c.seal({**common, "model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64, "horses": _horses(OTHER)}, "forecast_sha")
    note = c.seal({**at, **_people()}, "people_record_sha")
    mix = c.seal({**at, "release_sha": "2" * 64, "people_record_sha": note["people_record_sha"], **_mixed()}, "mix_record_sha")
    past, scale = _past()
    days = [[str(d.date()) for d in past.day[past.horse_id.eq(h)]] for h in IDS]
    read = c.seal({**at, "release_sha": "1" * 64, "reason": None, "horses": [{"horse_id": h, "runs": d} for h, d in zip(IDS, days, strict=True)]}, "past_record_sha")
    rows, cards = _rows(), _rows().assign(jockey_id="j1")
    (_, inputs_sha), = bundle.by_race([rows], SPEC).values()
    stage = c.seal({**at, "inputs_sha": inputs_sha}, "stage_record_sha")
    for model, part, value in ((bundle.FORM_MODEL, "", form), (bundle.PARENT_MODEL, "", parent), (bundle.PEOPLE_MODEL, "people", note), (bundle.PARENT_MODEL, "mix", mix),
                               (bundle.FORM_MODEL, "past", read), (bundle.STAGE_MODEL, "stage", stage)):
        _write(base / model / part / f"{RID}.json", value)
    _write(base / bundle.PARENT_MODEL / "inputs" / f"{raw['input_sha']}.json", raw)
    _write(base / bundle.PARENT_MODEL / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": parent["forecast_sha"], "form_forecast_sha": form["forecast_sha"], "mix_record_sha": mix["mix_record_sha"]}, "applied_sha"))
    nets = [study.Net(10, net.ITEMS, seed, SMALL).w for seed in (1, 2, 3)]
    for w in nets:
        w["line"] += RNG.normal(size=w["line"].shape).astype("float32") / 10
    monkeypatch.setattr(bundle, "load", lambda *a: ({"parent_release_sha": "2" * 64, "release_sha": "4" * 64, "files": {bundle.SPEC_FILE: "6" * 64}}, SPEC, nets))
    monkeypatch.setattr(bundle.deep, "load", lambda *a: ({"files": {bundle.deep.RUNS_FILE: "7" * 64}}, {"model": {"scale": scale}}))
    found = {"reason": None, "past": past}
    monkeypatch.setattr(bundle.deep, "sources", lambda *a: found)
    monkeypatch.setattr(s, "run_years_parent_for", lambda *a, **k: {"model_version": bundle.deep.MODEL})
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    seen = [rows]

    def publish(at=SEVEN):
        return bundle.publish(c.ROOT, {}, {"model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64}, DAY, cards, seen, clock=lambda: at)

    return SimpleNamespace(publish=publish, parent=parent, form=form, note=note, mix=mix, read=read, stage=stage, path=base / bundle.MODEL / f"{RID}.json",
                           found=found, seen=seen, base=base)


def test_v56_is_v44_moved_by_the_records_below_and_its_own_and_is_written_once(morning):
    assert morning.publish() == 1
    made, raw = c.sealed(c.read(morning.path), "forecast_sha"), morning.path.read_bytes()
    own = c.sealed(c.read(morning.path.parent / "net" / f"{RID}.json"), "net_record_sha")
    assert abs(sum(h["net"] for h in own["horses"])) < 1e-9 and max(h["net"] for h in own["horses"]) > .01 and len(own["horses"][0]["runs"]) == 8
    assert made["horses"] == net.displayed(morning.parent["horses"], morning.form["horses"], morning.note, morning.mix, own, bundle.WEIGHTS)[0]
    assert made["horses"] not in (morning.parent["horses"], morning.form["horses"])
    applied = c.sealed(c.read(morning.path.parent / "applied" / f"{RID}.json"), "applied_sha")
    assert (applied["parent_forecast_sha"], applied["form_forecast_sha"], applied["net_record_sha"]) == (
        morning.parent["forecast_sha"], morning.form["forecast_sha"], own["net_record_sha"])
    assert (made["model_version"], made["release_sha"], applied["kept_as_parent"], applied["reason"]) == (bundle.MODEL, "4" * 64, False, None)
    morning.seen.clear()
    assert morning.publish() == 0 and morning.path.read_bytes() == raw


def test_a_morning_whose_runs_cannot_be_read_keeps_v54_and_a_started_race_is_left(morning):
    morning.found.update(reason="RUN_POOL_COLLECTOR_STOPPED", past=None)
    assert morning.publish(dt.datetime.fromisoformat(POST)) == 0
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]
    assert c.read(morning.path.parent / "applied" / f"{RID}.json")["reason"] == "RUN_POOL_COLLECTOR_STOPPED"


def test_only_the_rows_v34_was_made_from_are_read_and_the_next_run_completes(morning):
    rows = morning.seen[0]
    morning.seen[0] = rows.assign(idm=rows.idm + 1)
    for _ in range(2):  # other rows, then none at all
        with pytest.raises(c.AutomationNotReady, match="RACE_NET_ROWS_MISSING"):
            morning.publish()
        assert not morning.path.exists()
        morning.seen.clear()
    morning.seen.append(rows)
    assert morning.publish() == 1


def test_a_format_change_or_other_runs_than_v44_read_are_refused(morning):
    rows = morning.seen[0]
    morning.seen[0] = rows.assign(track_code="turf")
    with pytest.raises(c.AutomationNotReady, match="RACE_NET_CATEGORY_FORMAT"):
        morning.publish()
    morning.seen[0] = rows
    morning.found["past"] = morning.found["past"].iloc[1:]
    with pytest.raises(c.AutomationNotReady, match="RACE_NET_RUNS_DIFFER"):
        morning.publish()


@pytest.mark.parametrize("part", ["form", "note", "mix", "read"])
def test_files_that_v54_was_not_made_from_are_refused(morning, part):
    model, folder, key = {"form": (bundle.FORM_MODEL, "", "forecast_sha"), "note": (bundle.PEOPLE_MODEL, "people", "people_record_sha"),
                          "mix": (bundle.PARENT_MODEL, "mix", "mix_record_sha"), "read": (bundle.FORM_MODEL, "past", "past_record_sha")}[part]
    other = {"release_sha": "8" * 64} if part == "read" else {"x": 1}
    _write(morning.base / model / folder / f"{RID}.json", c.seal({**{k: v for k, v in getattr(morning, part).items() if k != key}, **other}, key))
    with pytest.raises(c.AutomationNotReady, match="RACE_NET_PARENT_FORECAST"):
        morning.publish()
    assert not morning.path.exists()


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="RACE_NET_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DAY, None, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    assert order[-3:] == (s.PEOPLE_MODEL, s.OLD_MIX_MODEL, s.RACE_NET_MODEL)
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


def test_the_route_is_v54_without_a_record_and_v56_only_over_the_v54_it_names(wired, monkeypatch):
    parent = {"model_version": s.OLD_MIX_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-07-01"}
    monkeypatch.setattr(s, "race_net_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DAY, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2027-01-01", "valid_until": "2027-07-01"}, DAY, NOW)
    _write(s.race_net_path(c.ROOT, DAY, "active"), active)
    assert s.release_for(c.ROOT, DAY, now=NOW) == active and s.release_for(c.ROOT, DAY - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.PEOPLE_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_RACE_NET_PARENT_CHANGED"):
                s.release_for(c.ROOT, DAY, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_nets_and_the_confirmed_weights(tmp_path):
    folder = c.ROOT / "artifacts/stable-race-net/staging-v1/2027H1" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    got, spec, nets = bundle.load(folder, active, DAY)
    assert got["rule"]["weights"]["win"] == c.read(folder / bundle.EVIDENCE_FILE)["weights"]["net"][0] and len(nets) == 3
    assert [k for k, _ in spec["kinds"]] == [*study.CATEGORIES] and len(spec["columns"]) == 156  # the order the flags were learned in
    assert record["parent_release_sha"] == c.read(release.STAGED_V54 / "2027H1" / bundle.PARENT_MODEL / "manifest.json")["release_sha"]
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DAY), (active, dt.date(2027, 7, 1))):
        with pytest.raises(ValueError, match="RACE_NET_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "net-1.npz").write_bytes((folder / "net-2.npz").read_bytes())
    with pytest.raises(ValueError, match="RACE_NET_FILES"):
        bundle.nets_of(tmp_path)
    with pytest.raises(ValueError, match="RACE_NET_BINDING"):
        bundle.load(tmp_path, active, DAY)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    own = {f"scripts/stable_race_net/{n}.py" for n in ("__init__", "net", "bundle")}
    assert own <= set(bundle.CODE) and set(bundle.below.CODE) < set(bundle.CODE) and len(set(bundle.CODE)) == len(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)
    assert set(weight_job.below.CODE) < set(weight_job.CODE)


# ---------------------------------------------------------------- v57
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v56 morning and the v45 and v55 files of the same morning."""
    folder = s.artifact_root(c.ROOT) / DAY.isoformat()
    base = folder / bundle.MODEL
    people = c.seal({"race_id": RID, **_people()}, "people_record_sha")
    mix = c.seal({"race_id": RID, "people_record_sha": people["people_record_sha"], **_mixed()}, "mix_record_sha")
    own = c.seal({"race_id": RID, "mix_record_sha": mix["mix_record_sha"], **_own()}, "net_record_sha")
    forecast = {"race_id": RID, "release_sha": "0" * 64, "post_at": POST, "horses": _horses(), "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "race_net_parent_for", lambda *a, **k: {"model_version": s.OLD_MIX_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    _write(base / f"{RID}.json", forecast)
    _write(base / "net" / f"{RID}.json", own)
    _write(folder / bundle.PARENT_MODEL / "mix" / f"{RID}.json", mix)
    _write(folder / bundle.PEOPLE_MODEL / "people" / f"{RID}.json", people)
    _write(base / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "form_forecast_sha": "5" * 64, "net_record_sha": own["net_record_sha"]}, "applied_sha"))
    common = {"race_id": RID, "race_date": DAY.isoformat(), "post_at": POST, "kept": {"win": 0}}
    v45 = c.seal({**common, "model_version": weight_job.FORM_MODEL, "parent_forecast_sha": "5" * 64, "horses": _horses((.25, .25, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    v55 = c.seal({**common, "model_version": weight_job.MIX_MODEL, "release_sha": "9" * 64, "parent_forecast_sha": "8" * 64, "people_record_sha": people["people_record_sha"],
                  "mix_record_sha": mix["mix_record_sha"], "years_forecast_sha": v45["forecast_sha"], "horses": _horses((.24, .26, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    homes = {k: tmp_path / k for k in ("home", "mix_home", "years_home")}
    _write(homes["mix_home"] / DAY.isoformat() / f"{RID}.json", v55)
    _write(homes["years_home"] / DAY.isoformat() / f"{RID}.json", v45)
    where, half = tmp_path / "release", {"anchor": "2027-01-01", "valid_until": "2027-07-01"}
    parts = ({"model": bundle.MODEL, **half, "release_sha": "0" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.MIX_MODEL, **half, "release_sha": "9" * 64, "parent_release_sha": "3" * 64, "weight_model": weight_job.WEIGHT_MODEL,
              "weight_release_sha": "7" * 64})
    _write(where / "manifest.json", weight_job.manifest(*parts))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", **{k: [] for k in ("written", "carried", "pooled", "deepened", "longer", "solved", "apart", "mixed")}, "waiting": {}}

    monkeypatch.setattr(weight_job.below, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DAY, "v37 bundle", release=where, clock=lambda: dt.datetime.fromisoformat(f"2027-01-10T{at}:00+09:00"), **homes)

    return SimpleNamespace(cycle=cycle, homes=homes, v45=v45, v55=v55, mix=mix, own=own, people=people, seen=seen, parts=parts)


def test_v57_is_v45_moved_by_the_mornings_own_records_and_is_written_once(weighed):
    assert weighed.cycle()["netted"] == [RID] and weighed.seen == [s.OLD_MIX_MODEL]  # v37 to v55 ran over v54
    path = weighed.homes["home"] / DAY.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == net.displayed(weighed.v55["horses"], weighed.v45["horses"], weighed.people, weighed.mix, weighed.own, bundle.WEIGHTS)[0] != weighed.v55["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["mix_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v55["forecast_sha"])
    assert weighed.cycle("10:01")["netted"] == [] and path.read_bytes() == raw


@pytest.mark.parametrize(("home", "key"), [("mix_home", "parent_forecast_sha"), ("mix_home", "people_record_sha"), ("mix_home", "mix_record_sha"), ("years_home", "parent_forecast_sha")])
def test_v57_refuses_files_of_another_morning_and_a_race_that_started(weighed, home, key):
    assert weighed.cycle("15:00")["netted"] == []
    value = weighed.v55 if home == "mix_home" else weighed.v45
    _write(weighed.homes[home] / DAY.isoformat() / f"{RID}.json", c.seal({**{k: v for k, v in value.items() if k != "forecast_sha"}, key: "4" * 64}, "forecast_sha"))
    out = weighed.cycle()
    assert out["netted"] == [] and out["waiting"][RID] == "WEIGHT_RACE_NET_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_RACE_NET_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v56_the_job_is_todays_v55_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.OLD_MIX_MODEL})
    assert "netted" not in weighed.cycle() and weighed.seen == [s.OLD_MIX_MODEL] and not weighed.homes["home"].exists()


def test_v57_is_switched_on_only_over_its_own_v56_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-race-net/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    DEC, EVE = dt.date(2026, 12, 26), dt.datetime(2026, 12, 24, 3, 0, tzinfo=dt.UTC)
    halves = {h: c.read(staged / h / weight_job.MODEL / "manifest.json") for h in weight_release.HALVES}
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": bundle.PARENT_MODEL}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {
        "release_sha": halves["2026H2" if day.year == 2026 else "2027H1"]["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_RACE_NET_V56"):
        weight_release.activate(staged, report, DEC, home=home, now=EVE)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2026, 12, 24), home=home, now=EVE)
    assert list(weight_release.activate(staged, report, DEC, home=home, now=EVE)) == ["2026-12-26", "2027-01-01"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2026-12-25", "2026-12-26", "2027-06-30", "2027-07-01")]
    assert on == [None, "2026-07-01", "2027-01-01", None]
    assert weight_release.stop(DEC, home=home, now=EVE) == ["2026-07-01", "2027-01-01"]
    assert weight_release.v37.serving(home, DEC) is None
