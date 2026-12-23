"""v42 and v43: more of what each past run says, and trees over it. Files, contents, scores, one race, routes and refusals.
The whole table and the confirmed values are compared with the study's by `release material` and `release check`."""

import datetime as dt
import json
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import run_deep as D
from scripts.stable_base2007 import run_pool as study
from scripts.stable_base2007 import second_stage as S
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_run_pool import runs
from scripts.stable_run_reading import bundle, reading, release, weight_job, weight_release

DEC, NOW = dt.date(2026, 12, 26), dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.UTC)
SEVEN = dt.datetime(2026, 12, 26, 7, 35, tzinfo=s.JST)
D12, D13 = dt.date(2026, 12, 12), dt.date(2026, 12, 13)
RID = "202606010101"
SIZE = runs.HEADS * (len(runs.CONTEXT) + 1 + len(reading.ITEMS))
FLAT = {i: {"off": 0.0, "unit": 1.0, "mean": 0.0, "sd": 1.0} for i in reading.ITEMS}


def _table(horses="abcdefgh", n=90, seed=4):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({
        "day": pd.Timestamp("2026-06-06") + pd.to_timedelta(7 * rng.integers(0, 28, n), "D"), "horse_id": rng.choice(list(horses), n),
        "jockey_id": rng.choice(["j1", "j2", "j3"], n), "track_code": rng.integers(1, 3, n), "distance": rng.choice([1200., 1600., 2000.], n),
        "level": rng.normal(40, 8, n), "n": rng.integers(8, 19, n), "trouble": rng.integers(0, 2, n),
        **{i: rng.normal(size=n) for i in (*runs.ITEMS, *reading.STORED)}})
    t["race_id"] = t.day.dt.strftime("2026%m%d") + t.track_code.astype(str) + "001"  # the horses of one day and track ran together
    t.loc[t.index[::7], ["gap", "residual", "level", "ag_pace", "skb_r_wide"]] = np.nan
    return reading.typed(t.drop_duplicates(["horse_id", "day"]))


def _past(table=None, horses="abcdefgh"):
    return reading.Followers(_table() if table is None else table).past(set(horses), DEC)


def _booster(seed=3):
    rng, n = np.random.default_rng(seed), len(reading.ITEMS) + len(runs.CONTEXT) + len(reading.TODAY)
    x = rng.normal(size=(400, n))
    x[rng.random(x.shape) < .1] = np.nan
    return lgb.train({"verbose": -1, "num_leaves": 7, "min_data_in_leaf": 5, "boost_from_average": False}, lgb.Dataset(x, np.nan_to_num(x[:, 3] + x[:, 20])), 5)


def _own(seed=1, carry=(.1, .1, .3, .3)):
    rng, trees = np.random.default_rng(seed), _booster()
    return {"model": {"scale": FLAT, "weights": {k: [*carry, *rng.normal(0, .3, SIZE)] for k in reading.KINDS}}, "boosters": dict.fromkeys(reading.KINDS, trees)}


PEOPLE = pd.DataFrame({"race_id": RID, "horse_id": list("abcdefgh"), "jockey_id": ["j1", "j2"] * 4, "track_code": 1, "distance": 1600, "idm": np.arange(36., 44.)})
RACE = {"track_code": 1, "distance": 1600.0, "venue": "06", "level": 39.5, "size": 8}


# ---------------------------------------------------------------- the scores
def _studys(table, own):
    """The study's own additive score and trees for PEOPLE, with every unit set to one."""
    data = PEOPLE.assign(race_date=str(DEC))
    t = table.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True).assign(strength=lambda t: t.level)
    i, there = D.at(data, t)
    raw = np.concatenate([t[D.OWN].to_numpy(float)[i], D.rivals(t, i, there, np.array([np.datetime64(DEC).astype(int) - runs.LAG_DAYS] * len(data)))], axis=2)
    known = np.isfinite(raw) & there[..., None]
    value = np.clip(np.where(known, raw, 0), -runs.CLIP, runs.CLIP)
    m = len(runs.ITEMS)
    with release.patch.object(study.np, "nanmean", lambda *a, **k: np.zeros(m)), release.patch.object(study.np, "nanstd", lambda *a, **k: np.ones(m)):
        old = study.tensors(data, t)
    tensors = (np.concatenate([old[0], value], 2), np.concatenate([old[1], known], 2), old[2], old[3])
    scale = {**FLAT, **{i: {**FLAT[i], "off": 45.0 if i == "idm" else 0.0, "unit": 10.0} for i in ("idm", "soten", "ten", "agari", "pace")}}
    out = {}
    for k, w in own["model"]["weights"].items():
        w = np.asarray(w[runs.CARRY:])
        rows, slot = np.nonzero(tensors[3])
        far = t.distance.to_numpy()[i[rows, slot]]
        today = np.column_stack([np.log(1600 / far), np.full(len(rows), 1600.), np.ones(len(rows)), np.full(len(rows), 8.), tensors[3].sum(1)[rows]])
        x = np.concatenate([np.where(tensors[1], tensors[0], np.nan)[rows, slot], tensors[2][rows, slot], today], 1).astype("float32")
        trees = np.bincount(rows, D.shares(w, tensors)[rows, slot] * own["boosters"][k].predict(x, raw_score=True), len(data))
        out[k] = study.predict(w, tensors), trees
    return scale, out


def test_the_scores_are_the_studys():
    table, own = _table(), _own()
    scale, want = _studys(table, own)
    added, trees, days = reading.race_scores(PEOPLE, RACE, DEC, _past(table), {**own["model"], "scale": scale}, own["boosters"])
    for k in reading.KINDS:
        assert np.allclose(added[k], want[k][0], rtol=0, atol=1e-5) and np.abs(added[k]).max() > .01
        assert np.allclose(trees[k], want[k][1], rtol=0, atol=1e-5) and np.abs(trees[k]).max() > 1e-3
    assert max(map(len, days)) <= runs.RUNS and reading.NEW == [*D.OWN, *D.RIVALS] and reading.TODAY == D.TODAY


def test_nothing_later_than_a_week_before_the_race_is_used():
    """New runs of the horses themselves and of their old rivals, six days before the race, change nothing."""
    table = _table()
    late = table.day > pd.Timestamp(DEC) - pd.Timedelta(days=7)
    more = table.loc[~late].groupby("horse_id").tail(1).assign(day=pd.Timestamp("2026-12-20"), race_id="x", idm=99., residual=1.)
    a, b = (_past(t) for t in (table.loc[~late], pd.concat([table, more], ignore_index=True)))
    pd.testing.assert_frame_equal(a, b)
    assert a.rival_idm.notna().any() and a.day.max() <= pd.Timestamp("2026-12-19")


# ---------------------------------------------------------------- one day's files
def test_the_order_at_a_corner_and_the_pace_of_the_laps():
    assert reading.corner("(*3,1)-5=2,4") == {3: (0, 0), 1: (0, 1), 5: (2, 0), 2: (7, 0), 4: (8, 0)}
    assert reading.corner("3,1,3") == {} and reading.corner("") == {}
    laps = "".join(f"{v:3d}" for v in (125, 110, 115, 120, 120, 125))
    assert reading.pace(laps.ljust(54), 1200.) == pytest.approx(36.5 - 35.0)
    assert np.isnan(reading.pace(laps.ljust(54), 1400.)) and np.isnan(reading.pace("", np.nan))


def _ran(race="202606010101", n=8, shape=2.0):
    order = np.arange(1., n + 1)
    return pd.DataFrame({"race_id": race, "horse_id": [f"h{i}" for i in range(n)], "venue": "06", "track": 1, "distance": 1600., "order": order, "corner4": order,
                         "corners": [[0., 0., o] for o in order], "weight": 480 + order, "change": 30., "gap4": order - 1, "lane": 0., "move": 0., "raw_shape": shape,
                         "ag_lane4": np.nan, "ag_straight": np.nan})


def test_a_day_is_compared_with_the_days_before_it_only():
    cells = pd.DataFrame([["06", 1, 1600., 30., 30., 0., 30.]], columns=reading.CELLS)
    r, after = reading.flow(_ran(), cells)
    assert r["shape"].eq(1.0).all() and after[["shape_sum", "shape_n", "front_sum", "front_n"]].iloc[0].tolist() == pytest.approx([32, 31, 1, 31])
    assert r.ag_pace.iloc[0] == pytest.approx(.5) and r.ag_race.iloc[0] == pytest.approx(-.5) and r.ag_day.isna().all()  # no other race that day
    assert reading.flow(_ran(), cells.assign(shape_n=19.))[0]["shape"].isna().all()  # too few to know the usual pace
    pd.testing.assert_frame_equal(reading.flow(_ran(shape=9.), cells)[0][["ag_race"]], r[["ag_race"]])


def test_a_day_without_flow_or_comments_keeps_the_rest():
    own = _table().head(8).assign(race_id=RID, horse_id=[f"h{i}" for i in range(8)], n=8)[runs.FIELDS]
    t, _ = reading.one_day(own, _ran(), None, pd.DataFrame(columns=reading.CELLS))
    assert t[reading.WORDS].isna().all().all() and t.bw_diff.eq(20).all() and t.bw_field.sum() == pytest.approx(0)
    assert t.early.tolist() == pytest.approx([.5 - i / 7 for i in range(8)]) and t.gain.eq(0).all() and list(t) == reading.FIELDS
    with pytest.raises((ValueError, c.AutomationNotReady), match="RUN_READING_RUNNERS"):
        reading.one_day(own, _ran().iloc[1:], None, pd.DataFrame(columns=reading.CELLS))


def test_what_did_not_arrive_or_cannot_be_read_is_named(monkeypatch):
    member = lambda day: SimpleNamespace(raw=str(day).encode(), raw_sha256="a" * 64)  # noqa: E731
    saved = {"SED": {D12: member(D12), D13: member(D13)}, "SRB": {D12: member(D12)}, "SKB": {D12: member(D12)}}
    table = pd.concat([_table().head(8).assign(race_id=RID, horse_id=[f"h{i}" for i in range(8)], n=8, day=pd.Timestamp(d)) for d in (D12, D13)])[runs.FIELDS]
    monkeypatch.setattr(runs, "recent", lambda *a: (table, {D13: "NO_CARD"}, [{"day": str(d), "member_sha256": "a" * 64} for d in (D12, D13)]))
    monkeypatch.setattr(reading, "_saved", lambda *a: saved)
    monkeypatch.setattr(reading, "runners", lambda sed, srb, day: _ran())
    monkeypatch.setattr(reading, "words", lambda raw, day: (_ for _ in ()).throw(ValueError("broken")))
    t, missing, read = reading.recent(c.ROOT, D12, D13, SEVEN, None, pd.DataFrame(columns=reading.CELLS))
    assert missing == {D12: "COMMENTS_UNREADABLE", D13: "NO_CARD+NO_FLOW+NO_COMMENTS"} and len(t) == 16
    assert [(f["flow"], f["comments_sha256"]) for f in read] == [(True, None), (False, None)]
    saved["SED"][D13].raw_sha256 = "b" * 64
    with pytest.raises((ValueError, c.AutomationNotReady), match="RUN_READING_OTHER_RESULTS"):
        reading.recent(c.ROOT, D12, D13, SEVEN, None, pd.DataFrame(columns=reading.CELLS))


# ---------------------------------------------------------------- one race
def _horses(*ids, seed=7):
    n = len(ids)
    win = np.random.default_rng(seed).dirichlet(np.ones(n) * 5)
    p = {S.HEADS[0]: win, **{h: S.keep_sum(np.clip(win * k, 1e-3, .97), np.zeros(n, int), pd.Series({0: min(k, n - .5)})) for h, k in zip(S.HEADS[1:], (2., 3.), strict=True)}}
    return [{"horse_id": h, "horse_number": i + 1, **{k: float(p[k][i]) for k in S.HEADS}} for i, h in enumerate(ids)]


def _gaps(value=.4, reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, **dict.fromkeys(("win", "top3"), 0.0),
                                          **{k: (value if h == "a" else None) for k in bundle.RULE["carry_columns"]}} for h in "abcdefgh"]}


def test_v42_is_v36_moved_by_the_carry_the_runs_and_the_trees_and_the_sums_stay():
    mine = bundle.race_note({"reason": None, "past": _past()}, PEOPLE, _gaps(), DEC, _own())
    first, second = mine["horses"][:2]
    assert first["win"] - first["added_win"] - first["trees_win"] == pytest.approx(.4 * .8) and mine["race"] == RACE
    assert second["win"] == second["added_win"] + second["trees_win"] and any(h["trees_win"] for h in mine["horses"])
    under, parent = _horses(*"abcdefgh"), _horses(*"abcdefgh", seed=9)
    for h in mine["horses"]:  # small moves, so that no order breaks
        h["win"], h["top3"] = h["win"] / 9, h["win"] / 9
    out, stats = bundle.pool.displayed(under, parent, mine)
    assert stats["races_kept_as_parent"] == 0 and out != parent
    for head in S.HEADS:
        assert sum(h[head] for h in out) == pytest.approx(sum(h[head] for h in under), abs=1e-8)


def test_a_race_without_sources_keeps_v40():
    under, parent = _horses(*"abcdefgh"), _horses(*"abcdefgh", seed=9)
    for found, gaps in (({"reason": "X", "past": _past()}, _gaps()), ({"reason": None, "past": _past()}, _gaps(reason="Y"))):
        mine = bundle.race_note(found, PEOPLE, gaps, DEC, _own())
        assert mine["reason"] in ("X", "Y") and bundle.pool.displayed(under, parent, mine) == (parent, {"races": 1, "races_kept_as_parent": 1})


def test_a_bad_source_gives_a_reason_instead_of_an_error(monkeypatch):
    own = {"runs": _table(), "cells": pd.DataFrame(columns=reading.CELLS), "forecasts": None}
    for error in (ValueError("broken"), OSError("gone")):
        monkeypatch.setattr(reading, "recent", lambda *a, error=error: (_ for _ in ()).throw(error))
        found = bundle.sources({"runs_through": "2026-11-08"}, own, set("abc"), DEC, SEVEN)
        assert found["reason"] and found["past"] is None


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="RUN_READING_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DEC, None, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
        yield tmp_path


def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    for i in range(len(order)):  # race i is written up to order[i]
        for model in order[:i + 1]:
            path = s.forecast_path(c.ROOT, DEC, f"20260601010{i}", model=model)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"post_at": "2026-12-26T15:00:00+09:00", "input_as_of": SEVEN.isoformat()}))
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    serving, nine = {}, SEVEN.replace(hour=9, minute=0)
    monkeypatch.setattr(s, "release_for", lambda *a, **k: serving)
    for left, model in enumerate(order):
        serving["model_version"] = model
        assert len(bundle.waiting(c.ROOT, DEC, nine)) == left
        assert bundle.retry_cutoff(c.ROOT, DEC, nine, nine) == (SEVEN if left else nine)


def test_the_route_is_v40_without_a_record_and_v42_only_over_the_v40_it_names(wired, monkeypatch):
    parent = {"model_version": s.RUN_POOL_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-01-01"}
    monkeypatch.setattr(s, "run_reading_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2026-07-01", "valid_until": "2027-01-01"}, DEC, NOW)
    path = s.run_reading_path(c.ROOT, DEC, "active")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(active))
    assert s.release_for(c.ROOT, DEC, now=NOW) == active and s.release_for(c.ROOT, DEC - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.TEXT_STAGE_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_RUN_READING_PARENT_CHANGED"):
                s.release_for(c.ROOT, DEC, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_files_and_the_confirmed_coefficients(tmp_path):
    folder = c.ROOT / "artifacts/stable-run-reading/staging-v1/2026H2" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    _, own = bundle.load(folder, active, DEC)
    fixed, trees = release._fixed()
    assert own["runs"].day.max() < own["forecasts"].day.min()
    assert own["model"]["weights"] == {"win": fixed["coefficients"]["win"], "top3": fixed["coefficients"]["place"]}
    assert own["model"]["trees"] == {k: c.file_sha(p) for k, p in trees.items()}
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DEC), (active, dt.date(2027, 1, 5))):
        with pytest.raises(ValueError, match="RUN_READING_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / bundle.MODEL_FILE).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="RUN_READING_BINDING"):
        bundle.load(tmp_path, active, DEC)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_run_reading/{n}.py" for n in ("__init__", "reading", "bundle")} <= set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)


# ---------------------------------------------------------------- v43
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v42 morning, a v37 file and the v41 file made from it."""
    ids, post = [f"{i:010d}" for i in range(8)], "2026-12-26T15:00:00+09:00"
    base = s.artifact_root(c.ROOT) / DEC.isoformat() / bundle.MODEL
    note = c.seal({"race_id": RID, "carry_record_sha": "e" * 64, "reason": None,
                   "horses": [{"horse_id": h, "win": .1 * (i == 0), "top3": .05 * (i == 0)} for i, h in enumerate(ids)]}, "past_record_sha")
    forecast = {"race_id": RID, "release_sha": "0" * 64, "post_at": post, "horses": _horses(*ids), "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "run_reading_parent_for", lambda *a, **k: {"model_version": s.RUN_POOL_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    for path, v in ((base / f"{RID}.json", forecast), (base / "past" / f"{RID}.json", note),
                    (base / "applied" / f"{RID}.json", c.seal({"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "under_forecast_sha": "6" * 64,
                                                               "past_record_sha": note["past_record_sha"]}, "applied_sha"))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(v))
    common = {"race_id": RID, "race_date": DEC.isoformat(), "post_at": post, "kept": {"win": 0}}
    v37 = c.seal({**common, "model_version": weight_job.WEIGHT_MODEL, "release_sha": "7" * 64, "parent_forecast_sha": "6" * 64, "horses": _horses(*ids, seed=8)}, "forecast_sha")
    v41 = c.seal({**common, "model_version": weight_job.POOL_MODEL, "release_sha": "9" * 64, "parent_forecast_sha": "8" * 64, "carry_record_sha": "e" * 64,
                  "weight_forecast_sha": v37["forecast_sha"], "horses": _horses(*ids, seed=5)}, "forecast_sha")
    homes = {k: tmp_path / k for k in ("home", "weight_home", "pool_home")}
    for home, v in (("weight_home", v37), ("pool_home", v41)):
        (homes[home] / DEC.isoformat()).mkdir(parents=True)
        (homes[home] / DEC.isoformat() / f"{RID}.json").write_text(json.dumps(v))
    folder, half = tmp_path / "release", {"anchor": "2026-07-01", "valid_until": "2027-01-01"}
    folder.mkdir()
    parts = ({"model": bundle.MODEL, **half, "release_sha": "0" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.POOL_MODEL, **half, "release_sha": "9" * 64, "parent_release_sha": "3" * 64, "weight_model": weight_job.WEIGHT_MODEL, "weight_release_sha": "7" * 64})
    (folder / "manifest.json").write_text(json.dumps(weight_job.manifest(*parts)))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", "written": [], "carried": [], "pooled": [], "waiting": {}}

    monkeypatch.setattr(weight_job.below, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DEC, "v37 bundle", release=folder, clock=lambda: dt.datetime.fromisoformat(f"2026-12-26T{at}:00+09:00"), **homes)

    return SimpleNamespace(cycle=cycle, homes=homes, v37=v37, v41=v41, note=note, seen=seen, parts=parts)


def test_v43_is_v37_plus_the_mornings_own_record_and_is_written_once(weighed):
    assert weighed.cycle()["deepened"] == [RID] and weighed.seen == [s.RUN_POOL_MODEL]  # v37, v39 and v41 ran over v40
    path = weighed.homes["home"] / DEC.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == bundle.pool.displayed(weighed.v37["horses"], weighed.v41["horses"], weighed.note)[0] != weighed.v41["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["pool_forecast_sha"], made["weight_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v41["forecast_sha"], weighed.v37["forecast_sha"])
    assert weighed.cycle("10:01")["deepened"] == [] and path.read_bytes() == raw


def test_v43_refuses_files_of_another_morning_and_a_race_that_started(weighed):
    assert weighed.cycle("15:00")["deepened"] == []
    path = weighed.homes["pool_home"] / DEC.isoformat() / f"{RID}.json"
    path.write_text(json.dumps(c.seal({**{k: v for k, v in weighed.v41.items() if k != "forecast_sha"}, "parent_forecast_sha": "5" * 64}, "forecast_sha")))
    out = weighed.cycle()
    assert out["deepened"] == [] and out["waiting"][RID] == "WEIGHT_READING_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_READING_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v42_the_job_is_todays_v41_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.RUN_POOL_MODEL})
    assert "deepened" not in weighed.cycle() and weighed.seen == [s.RUN_POOL_MODEL] and not weighed.homes["home"].exists()


def test_v43_is_switched_on_only_over_its_own_v42_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-run-reading/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    halves = {h: c.read(staged / h / weight_job.MODEL / "manifest.json") for h in weight_release.HALVES}
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": "jrdb-stable-pl-flat-past-runs-v40"}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {
        "release_sha": halves["2026H2" if day.year == 2026 else "2027H1"]["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_READING_V42"):
        weight_release.activate(staged, report, DEC, home=home, now=NOW)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2026, 12, 23), home=home, now=NOW)
    assert list(weight_release.activate(staged, report, DEC, home=home, now=NOW)) == ["2026-12-26", "2027-01-01"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2026-12-25", "2026-12-26", "2027-06-30", "2027-07-01")]
    assert on == [None, "2026-07-01", "2027-01-01", None]
    assert weight_release.stop(DEC, home=home, now=NOW) == ["2026-07-01", "2027-01-01"]
    assert weight_release.v37.serving(home, DEC) is None
