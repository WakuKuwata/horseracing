"""v60 and v61: v56 and v57 with the three probabilities moved by a second net that also reads how strong the rivals of the past runs were. The strengths,
the runs, the form, publication, routes, refusals. The scores and values are compared with the confirmation's by `release check-scores` and `release check`."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import race_net as first_study
from scripts.stable_base2007 import race_net2 as study
from scripts.stable_race_net import net
from scripts.stable_rival_net import bundle, release, rivals, weight_job, weight_release
from scripts.stable_rollover2027 import chain_extension as chain

DAY, NOW = dt.date(2027, 1, 10), dt.datetime(2027, 1, 6, 3, 0, tzinfo=dt.UTC)
SEVEN, POST = dt.datetime(2027, 1, 10, 7, 35, tzinfo=s.JST), "2027-01-10T15:00:00+09:00"
RID, IDS = "202706010411", [f"20{20100000 + i}" for i in range(8)]
WIN, OTHER = (.3, .2, .15, .1, .1, .06, .05, .04), (.2, .3, .15, .1, .1, .06, .05, .04)
SCORES = [(.3, .4), (.2, -.1), (-.1, .2), (0., 0.), (-.2, -.3), (.1, .1), (-.15, -.2), (-.15, -.1)]
MIX, NET, RIVALS = [.9, .5, -.1, -.2, -.3, -.2, -.3, -.3], [.7, .9, .3, -.2, .1, -.6, -.5, -.7], [.8, .2, .4, -.1, -.4, -.3, .2, -.8]
RNG = np.random.default_rng(3)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _horses(win=WIN):
    return [{"horse_id": h, "horse_number": i + 1, "win_probability": p, "top2_probability": min(.95, 2 * p), "top3_probability": min(.97, 3 * p)}
            for i, (h, p) in enumerate(zip(IDS, win, strict=True))]


def _note(name, values, reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, "runs": [], name: float(v)} for h, v in zip(IDS, values, strict=True)]}


def _people(ran=3, reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, "runs": ran, "ability": a, "people": p} for h, (a, p) in zip(IDS, SCORES if ran else [(0., 0.)] * 8, strict=True)]}


# ---------------------------------------------------------------- the runs
def _table():
    """A small world of finished races: 40 horses, 60 race days to 2027-01-02, turf and dirt; the first of IDS has 14 runs, the fourth 3 (one
    in a field of four, one more than three years ago)."""
    out, others = [], [f"o{i}" for i in range(40)]
    for k in range(60):
        day = pd.Timestamp("2027-01-02") - pd.Timedelta(days=21 * k)
        field = [*RNG.choice(others, 3 + k % 6, replace=False), *([IDS[0]] if k % 4 == 1 and k < 54 else []), *([IDS[3]] if k in (2, 6, 56) else [])]
        gaps = -np.sort(RNG.random(len(field))) * 2
        out += [{"day": day, "race_id": f"2026{k:08d}", "horse_id": h, "jockey_id": "j1", "track_code": 1 + k % 2, "distance": 1600., "level": 50., "n": len(field),
                 "trouble": 0., "time_gap": g - gaps[0]} for h, g in zip(field, gaps, strict=True)]
    t = pd.DataFrame(out)
    for k in bundle.reading.FIELDS:
        if k not in t:
            t[k] = RNG.normal(size=len(t))
    return bundle.reading.typed(t)


def test_past_races_are_as_strong_as_the_study_sees_them(monkeypatch, tmp_path):
    t = _table()
    found = bundle.seen_from(t, set(IDS), DAY)
    a = t[["day", "race_id", "horse_id", "track_code", "time_gap"]].rename(columns={"time_gap": "gap"})
    a = a.assign(race_date=a.day.dt.strftime("%Y-%m-%d"), day=study.A.days(a.day)).sort_values(["day", "race_id", "horse_id"], kind="stable").reset_index(drop=True)
    monkeypatch.setattr(study.A, "HOME", tmp_path)
    (tmp_path / "setting.json").write_text(json.dumps({"chosen": {"half": 365., "horse": .5, "surface": 1.}}))
    runs = found["past"].reset_index(drop=True)
    card = pd.DataFrame({"race_id": RID, "horse_id": runs.horse_id, "race_date": DAY.isoformat()})
    want, _ = study.levels(card, runs.assign(day=runs.day), np.arange(len(runs))[:, None], np.ones((len(runs), 1), bool), a)
    got = found["levels"].reindex(pd.MultiIndex.from_frame(runs[["race_id", "horse_id"]])).to_numpy(float)
    np.testing.assert_allclose(got, want[:, 0], atol=1e-6)
    small = runs.n.to_numpy() < 5
    old = (pd.Timestamp(DAY) - runs.day).dt.days.to_numpy() >= 1096 + 7
    assert np.isnan(got[small | old, 1]).all() and np.isnan(got[old]).all() and np.isfinite(got[~old][:, [0, 2]]).all() and old.any() and small.any() and np.isfinite(got[:, 1]).any()


def test_nothing_after_the_lag_is_seen():
    t = _table()
    later = t.assign(day=t.day.max() + pd.Timedelta(days=2), race_id="202701020101").head(6)  # 6 days before the target
    noisy = bundle.seen_from(pd.concat([t, later], ignore_index=True), set(IDS), DAY)
    plain = bundle.seen_from(t, set(IDS), DAY)
    for key in ("past", "solved", "levels"):
        pd.testing.assert_frame_equal(noisy[key], plain[key])
    assert noisy["counts"].to_dict() == plain["counts"].to_dict()


def _scale():
    return {"items": {k: {"off": 0., "unit": 1., "mean": .1, "sd": 2.} for k in bundle.reading.ITEMS}, "level": [[.3, .3], [.7, .2], [.5, .6]]}


def test_the_runs_are_v56s_with_three_more_items_and_a_count_up_to_twelve():
    found = bundle.seen_from(_table(), set(IDS), DAY)
    people, race = pd.DataFrame({"horse_id": IDS, "jockey_id": "j1"}), {"track_code": 1, "distance": 1800., "venue": "06", "level": 52., "size": 8}
    r, there, days = rivals.tensor(people, race, DAY, found, _scale())
    plain, _, _ = net.tensor(people, race, DAY, found["past"], _scale()["items"])
    assert r.shape == (8, 8, rivals.ITEMS) and r.dtype == np.float32 and there.sum(1).tolist() == [8, 0, 0, 3, 0, 0, 0, 0] and len(days[0]) == 8
    np.testing.assert_array_equal(r[..., :net.ITEMS - 1], plain[..., :-1].astype("float16").astype("float32"))
    np.testing.assert_allclose(r[0, :, net.ITEMS - 1], 8 / 3, rtol=1e-3)  # twelve of its fourteen runs, though eight are read
    np.testing.assert_allclose(r[3, :3, net.ITEMS - 1], -1 / 3, rtol=1e-3)
    own = found["past"].loc[found["past"].horse_id.eq(IDS[3])].iloc[0]
    want = (found["levels"].loc[(own.race_id, IDS[3])].to_numpy(float) - [.3, .7, .5]) / [.3, .2, .6]
    np.testing.assert_allclose(r[3, 0, net.ITEMS:], np.nan_to_num(np.clip(want, -4, 4)), atol=2e-3)
    assert (r[there == 0] == 0).all() and np.isfinite(r).all()


SPEC = {"columns": ["distance", "idm", "track_code", "sex_code", "venue_code", "joken_code", "grade_code"], "numbers": ["distance", "idm", "ability"], "kinds": [["track_code", ["2", "1"]], ["sex_code", ["1", "2", "?"]]],
        "scale": {"columns": [["scale", [1800., 400.]], ["rank", np.linspace(20, 80, 21).tolist()], ["rank", np.linspace(-1, 1, 21).tolist()]], "missing": [1]},
        "runs_scale": _scale(), "nets": {}}
SMALL = {"run": 5, "heads": 2, "horse": 6, "race": 4, "drop_in": 0., "drop": 0.}


def _rows(n=8):
    return pd.DataFrame({"race_id": RID, "horse_id": IDS[:n], "distance": 1800, "idm": [55., None, 61., 48., 70., 33., 90., 52.][:n],
                         "track_code": 1, "sex_code": pd.array(["1", "2", None, "1", "1", "2", "1", "1"][:n], dtype="string"),
                         "venue_code": "06", "joken_code": "A3", "grade_code": "5"})


def test_the_strength_is_one_more_column_and_the_net_is_the_studys():
    rows, own = _rows(), np.linspace(-.8, .9, 8)
    x = rivals.columns(rows, own, SPEC)
    raw = np.column_stack([rows.distance, rows.idm, own]).astype("float32")
    flags = np.column_stack([(first_study.text(rows, k) == v).to_numpy("float32") for k, some in SPEC["kinds"] for v in some])
    np.testing.assert_array_equal(x, first_study.read(raw, flags, np.array([0]), SPEC["scale"]).astype("float16").astype("float32"))
    r, there = RNG.normal(size=(8, 8, 7)).astype("float32"), (RNG.random((8, 8)) > .4).astype("float32")
    made = study.Net(x.shape[1], 7, 1, {**study.SHAPE, **SMALL})
    want = made.forward(x, r, there, np.array([0]), np.array([8]))[0]["score"].v[:, 0]
    np.testing.assert_allclose(net.forward(made.w, x, r, there), want, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- the form
def _records():
    return _people(), _note("mix", MIX), _note("net", NET), _note("rivals", RIVALS)


def test_v44_moves_by_every_term_as_confirmed_and_v56_is_only_what_stays():
    base, parent = _horses(), _horses(OTHER)
    moved, kept = rivals.displayed(parent, base, *_records(), bundle.WEIGHTS)
    now, new = (np.array([[h[k] for k in rivals.HEADS] for h in t]) for t in (base, moved))
    x = np.column_stack([SCORES, MIX, NET, RIVALS])
    (a, *b), (k, *d) = bundle.WEIGHTS["win"], bundle.WEIGHTS["top3"]
    want = now[:, 0] ** (1 + a) * np.exp(x @ b)
    np.testing.assert_allclose(new[:, 0], want / want.sum() * now[:, 0].sum(), rtol=1e-12)
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    for i in (1, 2):
        shift = logit(new[:, i]) - logit(now[:, i]) - k * logit(now[:, 2]) - x @ d
        np.testing.assert_allclose(shift, shift[0], atol=1e-9)
    np.testing.assert_allclose(new.sum(0), now.sum(0), rtol=1e-9)
    assert not kept and [h["horse_number"] for h in moved] == list(range(1, 9))


def test_a_race_that_v56_left_or_that_would_fall_out_of_order_stays_v56():
    base, parent = _horses(), _horses(OTHER)
    tight = [{**h, "top2_probability": h["win_probability"] + 1e-6} for h in base]
    people, mix, first, own = _records()
    for form, *notes in ((base, people, _note("mix", MIX, "MIX_NOT_MADE"), first, own), (base, _people(0, "ABILITY_NO_PAST_RUNS"), mix, first, own),
                         (base, people, mix, _note("net", NET, "X"), own), (base, people, mix, first, _note("rivals", RIVALS, "Y")), (tight, people, mix, first, own)):
        assert rivals.displayed(parent, form, *notes, bundle.WEIGHTS) == (parent, True)
    with pytest.raises(c.AutomationNotReady, match="RIVAL_NET_RUNNERS"):
        rivals.displayed(parent, base, people, mix, first, {"reason": None, "horses": own["horses"][::-1]}, bundle.WEIGHTS)


# ---------------------------------------------------------------- one morning
@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path / "forecast")
        yield tmp_path / "forecast"


@pytest.fixture
def morning(wired, monkeypatch):
    base, found = wired / DAY.isoformat(), bundle.seen_from(_table(), set(IDS), DAY)
    raw, at = c.seal({"kind": "v56"}, "input_sha"), {"race_id": RID, "input_as_of": SEVEN.isoformat()}
    common = {**at, "post_at": POST, "input_sha": raw["input_sha"]}
    form = c.seal({**common, "model_version": bundle.FORM_MODEL, "release_sha": "1" * 64, "horses": _horses()}, "forecast_sha")
    parent = c.seal({**common, "model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64, "horses": _horses(OTHER)}, "forecast_sha")
    strength = rivals.strengths(found["solved"], IDS, 1)
    people = _people()
    for h, v in zip(people["horses"], strength - strength.mean(), strict=True):
        h["ability"] = float(v)
    note = c.seal({**at, **people}, "people_record_sha")
    mix = c.seal({**at, "people_record_sha": note["people_record_sha"], **_note("mix", MIX)}, "mix_record_sha")
    rows, cards = _rows(), _rows().assign(jockey_id="j1")
    (_, inputs_sha), = bundle.below.by_race([rows], SPEC).values()
    stage = c.seal({**at, "inputs_sha": inputs_sha}, "stage_record_sha")
    days = [[str(d.date()) for d in found["past"].day[found["past"].horse_id.eq(h)]] for h in IDS]
    own = _note("net", NET)
    for h, d in zip(own["horses"], days, strict=True):
        h["runs"] = d
    first = c.seal({**at, "release_sha": "2" * 64, "inputs_sha": inputs_sha, "mix_record_sha": mix["mix_record_sha"], **own}, "net_record_sha")
    for model, part, value in ((bundle.FORM_MODEL, "", form), (bundle.PARENT_MODEL, "", parent), (bundle.PEOPLE_MODEL, "people", note), (bundle.MIX_MODEL, "mix", mix),
                               (bundle.PARENT_MODEL, "net", first), (bundle.STAGE_MODEL, "stage", stage)):
        _write(base / model / part / f"{RID}.json", value)
    _write(base / bundle.PARENT_MODEL / "inputs" / f"{raw['input_sha']}.json", raw)
    _write(base / bundle.PARENT_MODEL / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": parent["forecast_sha"], "form_forecast_sha": form["forecast_sha"], "net_record_sha": first["net_record_sha"]}, "applied_sha"))
    nets = [first_study.Net(12, rivals.ITEMS, seed, SMALL).w for seed in (1, 2, 3)]
    for w in nets:
        w["line"] += RNG.normal(size=w["line"].shape).astype("float32") / 10
    monkeypatch.setattr(bundle, "load", lambda *a: ({"parent_release_sha": "2" * 64, "release_sha": "4" * 64, "files": {bundle.SPEC_FILE: "6" * 64}}, SPEC, nets))
    monkeypatch.setattr(bundle.deep, "load", lambda *a: ({"files": {bundle.deep.RUNS_FILE: "7" * 64}}, {}))
    monkeypatch.setattr(bundle, "sources", lambda *a: found)
    monkeypatch.setattr(s, "run_years_parent_for", lambda *a, **k: {"model_version": bundle.deep.MODEL})
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(bundle, "CARDS", ["race_id", "horse_id", "jockey_id", "track_code", "distance", "idm"])
    seen = [rows]

    def publish(at=SEVEN):
        return bundle.publish(c.ROOT, {}, {"model_version": bundle.PARENT_MODEL, "release_sha": "2" * 64}, DAY, cards.fillna({"idm": 50.}), seen, clock=lambda: at)

    return SimpleNamespace(publish=publish, parent=parent, form=form, note=note, mix=mix, first=first, stage=stage, path=base / bundle.MODEL / f"{RID}.json",
                           found=found, seen=seen, base=base)


def test_v60_is_v44_moved_by_the_records_below_and_its_own_and_is_written_once(morning):
    assert morning.publish() == 1
    made, raw = c.sealed(c.read(morning.path), "forecast_sha"), morning.path.read_bytes()
    own = c.sealed(c.read(morning.path.parent / "rivals" / f"{RID}.json"), "rivals_record_sha")
    assert abs(sum(h["rivals"] for h in own["horses"])) < 1e-9 and max(h["rivals"] for h in own["horses"]) > .01 and len(own["horses"][0]["runs"]) == 8
    assert made["horses"] == rivals.displayed(morning.parent["horses"], morning.form["horses"], morning.note, morning.mix, morning.first, own, bundle.WEIGHTS)[0]
    assert made["horses"] not in (morning.parent["horses"], morning.form["horses"])
    applied = c.sealed(c.read(morning.path.parent / "applied" / f"{RID}.json"), "applied_sha")
    assert (applied["parent_forecast_sha"], applied["form_forecast_sha"], applied["rivals_record_sha"]) == (
        morning.parent["forecast_sha"], morning.form["forecast_sha"], own["rivals_record_sha"])
    assert (made["model_version"], made["release_sha"], applied["kept_as_parent"], applied["reason"]) == (bundle.MODEL, "4" * 64, False, None)
    morning.seen.clear()
    assert morning.publish() == 0 and morning.path.read_bytes() == raw


def test_a_morning_whose_runs_cannot_be_read_keeps_v56_and_a_started_race_is_left(morning):
    morning.found.clear()
    morning.found.update(reason="RUN_POOL_COLLECTOR_STOPPED")
    assert morning.publish(dt.datetime.fromisoformat(POST)) == 0
    assert morning.publish() == 1 and c.read(morning.path)["horses"] == morning.parent["horses"]
    assert c.read(morning.path.parent / "applied" / f"{RID}.json")["reason"] == "RUN_POOL_COLLECTOR_STOPPED"


def test_only_the_rows_v34_was_made_from_are_read_and_the_next_run_completes(morning):
    rows = morning.seen[0]
    morning.seen[0] = rows.assign(idm=rows.idm + 1)
    for _ in range(2):  # other rows, then none at all
        with pytest.raises(c.AutomationNotReady, match="RIVAL_NET_ROWS_MISSING"):
            morning.publish()
        assert not morning.path.exists()
        morning.seen.clear()
    morning.seen.append(rows)
    assert morning.publish() == 1


def test_other_runs_than_v56_read_or_other_strengths_than_v48_solved_are_refused(morning):
    solved, past = morning.found["solved"], morning.found["past"]
    morning.found["solved"] = solved.assign(strength=solved.strength * 1.01)
    with pytest.raises(c.AutomationNotReady, match="RIVAL_NET_STRENGTHS_DIFFER"):
        morning.publish()
    morning.found.update(solved=solved, past=past.iloc[1:])
    with pytest.raises(c.AutomationNotReady, match="RIVAL_NET_RUNS_DIFFER"):
        morning.publish()


@pytest.mark.parametrize("part", ["form", "note", "mix", "first", "stage"])
def test_files_that_v56_was_not_made_from_are_refused(morning, part):
    model, folder, key = {"form": (bundle.FORM_MODEL, "", "forecast_sha"), "note": (bundle.PEOPLE_MODEL, "people", "people_record_sha"),
                          "mix": (bundle.MIX_MODEL, "mix", "mix_record_sha"), "first": (bundle.PARENT_MODEL, "net", "net_record_sha"),
                          "stage": (bundle.STAGE_MODEL, "stage", "stage_record_sha")}[part]
    other = {"inputs_sha": "8" * 64} if part == "stage" else {"x": 1}
    _write(morning.base / model / folder / f"{RID}.json", c.seal({**{k: v for k, v in getattr(morning, part).items() if k != key}, **other}, key))
    with pytest.raises(c.AutomationNotReady, match="RIVAL_NET_PARENT_FORECAST"):
        morning.publish()
    assert not morning.path.exists()


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="RIVAL_NET_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DAY, None, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    assert order[-3:] == (s.OLD_MIX_MODEL, s.RACE_NET_MODEL, s.RIVAL_NET_MODEL)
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


def test_the_route_is_v56_without_a_record_and_v60_only_over_the_v56_it_names(wired, monkeypatch):
    parent = {"model_version": s.RACE_NET_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-07-01"}
    monkeypatch.setattr(s, "rival_net_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DAY, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2027-01-01", "valid_until": "2027-07-01"}, DAY, NOW)
    _write(s.rival_net_path(c.ROOT, DAY, "active"), active)
    assert s.release_for(c.ROOT, DAY, now=NOW) == active and s.release_for(c.ROOT, DAY - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.OLD_MIX_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_RIVAL_NET_PARENT_CHANGED"):
                s.release_for(c.ROOT, DAY, now=NOW)


def test_the_staged_bundle_names_its_exception_parent_nets_and_the_fixed_weights(tmp_path):
    folder = c.ROOT / "artifacts/stable-rival-net/staging-v1/2027H1" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    got, spec, nets = bundle.load(folder, active, DAY)
    evidence = c.read(folder / bundle.EVIDENCE_FILE)
    assert got["rule"]["weights"]["win"] == evidence["weights"]["net2"][0] and len(nets) == 3 and len(spec["columns"]) == 156 and spec["numbers"][-1] == "ability"
    assert evidence["verdict"] == got["exception"]["verdict"] == "NOT_CONFIRMED" and got["exception"]["not_met"] == ["recent"]  # never told as confirmed
    assert record["parent_release_sha"] == c.read(release.STAGED_V56 / "2027H1" / bundle.PARENT_MODEL / "manifest.json")["release_sha"]
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DAY), (active, dt.date(2027, 7, 1))):
        with pytest.raises(ValueError, match="RIVAL_NET_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "net-1.npz").write_bytes((folder / "net-2.npz").read_bytes())
    with pytest.raises(ValueError, match="RIVAL_NET_FILES"):
        bundle.nets_of(tmp_path)
    with pytest.raises(ValueError, match="RIVAL_NET_BINDING"):
        bundle.load(tmp_path, active, DAY)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    own = {f"scripts/stable_rival_net/{n}.py" for n in ("__init__", "rivals", "bundle")}
    assert own <= set(bundle.CODE) and set(bundle.below.CODE) < set(bundle.CODE) and len(set(bundle.CODE)) == len(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)
    assert set(weight_job.below.CODE) < set(weight_job.CODE)


# ---------------------------------------------------------------- v61
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v60 morning and the v45 and v57 files of the same morning."""
    folder = s.artifact_root(c.ROOT) / DAY.isoformat()
    base, (people, mix, first, own) = folder / bundle.MODEL, _records()
    people = c.seal({"race_id": RID, **people}, "people_record_sha")
    mix = c.seal({"race_id": RID, "people_record_sha": people["people_record_sha"], **mix}, "mix_record_sha")
    first = c.seal({"race_id": RID, "mix_record_sha": mix["mix_record_sha"], **first}, "net_record_sha")
    own = c.seal({"race_id": RID, "net_record_sha": first["net_record_sha"], **own}, "rivals_record_sha")
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "rival_net_parent_for", lambda *a, **k: {"model_version": s.RACE_NET_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    for path, value in ((base / f"{RID}.json", {"race_id": RID, "release_sha": "0" * 64, "post_at": POST, "horses": _horses(), "forecast_sha": "f" * 64}),
                        (base / "rivals" / f"{RID}.json", own), (folder / bundle.PARENT_MODEL / "net" / f"{RID}.json", first),
                        (folder / bundle.MIX_MODEL / "mix" / f"{RID}.json", mix), (folder / bundle.PEOPLE_MODEL / "people" / f"{RID}.json", people)):
        _write(path, value)
    _write(base / "applied" / f"{RID}.json", c.seal(
        {"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "form_forecast_sha": "5" * 64, "rivals_record_sha": own["rivals_record_sha"]}, "applied_sha"))
    common = {"race_id": RID, "race_date": DAY.isoformat(), "post_at": POST, "kept": {"win": 0}}
    v45 = c.seal({**common, "model_version": weight_job.FORM_MODEL, "parent_forecast_sha": "5" * 64, "horses": _horses((.25, .25, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
    v57 = c.seal({**common, "model_version": weight_job.NET_MODEL, "release_sha": "9" * 64, "parent_forecast_sha": "8" * 64, "people_record_sha": people["people_record_sha"],
                  "mix_record_sha": mix["mix_record_sha"], "net_record_sha": first["net_record_sha"], "years_forecast_sha": v45["forecast_sha"],
                  "horses": _horses((.24, .26, .15, .1, .1, .06, .05, .04))}, "forecast_sha")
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

    return SimpleNamespace(cycle=cycle, homes=homes, v45=v45, v57=v57, records=(people, mix, first, own), seen=seen, parts=parts)


def test_v61_is_v45_moved_by_the_mornings_own_records_and_is_written_once(weighed):
    assert weighed.cycle()["rivalled"] == [RID] and weighed.seen == [s.RACE_NET_MODEL]  # v37 to v57 ran over v56
    path = weighed.homes["home"] / DAY.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == rivals.displayed(weighed.v57["horses"], weighed.v45["horses"], *weighed.records, bundle.WEIGHTS)[0] != weighed.v57["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["net_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v57["forecast_sha"])
    assert weighed.cycle("10:01")["rivalled"] == [] and path.read_bytes() == raw


@pytest.mark.parametrize(("home", "key"), [("net_home", "parent_forecast_sha"), ("net_home", "people_record_sha"), ("net_home", "mix_record_sha"),
                                           ("net_home", "net_record_sha"), ("years_home", "parent_forecast_sha")])
def test_v61_refuses_files_of_another_morning_and_a_race_that_started(weighed, home, key):
    assert weighed.cycle("15:00")["rivalled"] == []
    value = weighed.v57 if home == "net_home" else weighed.v45
    _write(weighed.homes[home] / DAY.isoformat() / f"{RID}.json", c.seal({**{k: v for k, v in value.items() if k != "forecast_sha"}, key: "4" * 64}, "forecast_sha"))
    out = weighed.cycle()
    assert out["rivalled"] == [] and out["waiting"][RID] == "WEIGHT_RIVAL_NET_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_RIVAL_NET_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v60_the_job_is_todays_v57_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.RACE_NET_MODEL})
    assert "rivalled" not in weighed.cycle() and weighed.seen == [s.RACE_NET_MODEL] and not weighed.homes["home"].exists()


def test_v61_is_switched_on_only_over_its_own_v60_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-rival-net/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    first_day, eve = dt.date(2026, 12, 27), dt.datetime(2026, 12, 26, 3, 0, tzinfo=dt.UTC)
    halves = {h: c.read(staged / h / weight_job.MODEL / "manifest.json") for h in weight_release.HALVES}
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": bundle.PARENT_MODEL}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {
        "release_sha": halves["2026H2" if day.year == 2026 else "2027H1"]["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_RIVAL_NET_V60"):
        weight_release.activate(staged, report, first_day, home=home, now=eve)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2026, 12, 26), home=home, now=eve)
    assert list(weight_release.activate(staged, report, first_day, home=home, now=eve)) == ["2026-12-27", "2027-01-01"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2026-12-26", "2026-12-27", "2027-06-30", "2027-07-01")]
    assert on == [None, "2026-07-01", "2027-01-01", None]
    assert weight_release.stop(first_day, home=home, now=eve) == ["2026-07-01", "2027-01-01"]
    assert weight_release.v37.serving(home, first_day) is None


def test_a_shifted_day_reads_the_results_that_had_arrived_when_the_known_values_were_made(monkeypatch):
    asked, forecast = [], release.forecast
    monkeypatch.setattr(forecast, "_history_with_form", lambda *a, **k: asked.append((a[4], k)))
    monkeypatch.setattr(forecast, "_recent", lambda *a, **k: asked.append((a[1], k)))
    end, early, late = dt.date(2027, 1, 3), release.KNOWN_MADE - dt.timedelta(days=5), release.KNOWN_MADE + dt.timedelta(days=16)
    with release._as_of(release.KNOWN_MADE):
        for cutoff in (early, late):
            forecast._history_with_form("release", "path", "rows", end, cutoff, recover=True)
            forecast._recent(end, cutoff, days={end})
    forecast._recent(end, late)
    assert asked == [(early, {"recover": True}), (early, {"days": {end}}), (release.KNOWN_MADE, {"recover": True}), (release.KNOWN_MADE, {"days": {end}}), (late, {})]
