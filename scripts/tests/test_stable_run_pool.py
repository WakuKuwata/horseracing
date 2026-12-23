"""v40 and v41: each past run weighed by how close it is to today's race. Reading, scores, one race, routes and refusals."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import run_pool as study
from scripts.stable_base2007 import second_stage as S
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_run_pool import bundle, release, runs, weight_job, weight_release

DEC, NOW = dt.date(2026, 12, 26), dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.UTC)
SEVEN = dt.datetime(2026, 12, 26, 7, 35, tzinfo=s.JST)
D12, D13, D19 = dt.date(2026, 12, 12), dt.date(2026, 12, 13), dt.date(2026, 12, 19)
RID = "202606010101"
SIZE = runs.HEADS * (len(runs.CONTEXT) + 1 + len(runs.ITEMS))
FLAT = {i: {"off": 0.0, "unit": 1.0, "mean": 0.0, "sd": 1.0} for i in runs.ITEMS}


def _table(horses="abcdefgh", n=90, seed=4):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({
        "day": pd.Timestamp("2026-06-06") + pd.to_timedelta(7 * rng.integers(0, 28, n), "D"), "horse_id": rng.choice(list(horses), n),
        "jockey_id": rng.choice(["j1", "j2", "j3"], n), "track_code": rng.integers(1, 3, n), "distance": rng.choice([1200., 1600., 2000.], n),
        "level": rng.normal(40, 8, n), "n": rng.integers(8, 19, n), "trouble": rng.integers(0, 2, n), **{i: rng.normal(size=n) for i in runs.ITEMS}})
    t["race_id"] = [f"2026{v:02d}01{i:04d}" for i, v in enumerate(rng.integers(1, 11, n))]
    t.loc[t.index[::7], ["gap", "residual", "level"]] = np.nan
    return runs.typed(t.drop_duplicates(["horse_id", "day"]))


def _model(seed=1, carry=(.1, .1, .3, .3)):
    rng = np.random.default_rng(seed)
    return {"scale": FLAT, "weights": {k: [*carry, *rng.normal(0, .3, SIZE)] for k in ("win", "top3")}}


PEOPLE = pd.DataFrame({"race_id": RID, "horse_id": list("abcdefgh"), "jockey_id": ["j1", "j2"] * 4, "track_code": 1, "distance": 1600, "idm": np.arange(36., 44.)})
RACE = {"track_code": 1, "distance": 1600.0, "venue": "06", "level": 39.5, "size": 8}


# ---------------------------------------------------------------- the scores
def test_the_scores_are_the_studys():
    table, model = _table(), _model()
    data = PEOPLE.assign(race_date=str(DEC))
    with release.patch.object(study.np, "nanmean", lambda *a, **k: np.zeros(len(runs.ITEMS))), release.patch.object(study.np, "nanstd", lambda *a, **k: np.ones(len(runs.ITEMS))):
        # the study's own units for the indices (idm less 45, tens) are part of the bundle's scale
        tensors = study.tensors(data, table.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True))
    scale = {i: {**FLAT[i], "off": 45.0 if i == "idm" else 0.0, "unit": 10.0 if i in ("idm", "soten", "ten", "agari", "pace") else 1.0} for i in runs.ITEMS}
    got, days = runs.race_scores(PEOPLE, RACE, DEC, table, {**model, "scale": scale})
    for k, v in got.items():
        assert np.allclose(v, study.predict(np.asarray(model["weights"][k][runs.CARRY:]), tensors), rtol=0, atol=1e-5) and np.abs(v).max() > .01
    assert [len(d) for d in days] == tensors[3].sum(1).astype(int).tolist()
    assert (runs.ITEMS, runs.CONTEXT, runs.RUNS, runs.HEADS) == (study.ITEMS, study.CONTEXT, study.RUNS, study.HEADS)


def test_nothing_later_than_a_week_before_the_race_is_used():
    table = _table()
    late = table.day > pd.Timestamp(DEC) - pd.Timedelta(days=7)
    more = pd.concat([table, table.loc[~late].groupby("horse_id").tail(1).assign(day=pd.Timestamp("2026-12-20"), race_id="x")], ignore_index=True)
    a, b = (runs.race_scores(PEOPLE, RACE, DEC, t, _model()) for t in (table.loc[~late], more))
    assert all(np.array_equal(a[0][k], b[0][k]) for k in a[0]) and a[1] == b[1]


# ---------------------------------------------------------------- reading a recent day
def _results(day_races):
    rows = [{"race_id": r, "horse_id": h, "finish_order": o, "abnormal_code": 0, "finish_time": 95. + o, "last_3f": 34. + o, "distance": 1600., "track_code": t,
             "odds": x, "jockey_id": "j1", "idm": 40., "soten": 40., "ten": 0., "agari": 0., "pace": 0., "deokure": 0., "furi": float(o == 2)}
            for r, t, field in day_races for h, o, x in field]
    return pd.DataFrame(rows)


def _member(day):
    return SimpleNamespace(day=day, raw=str(day).encode(), raw_sha256="a" * 64, available_at="2026-12-18T10:00:00+09:00")


@pytest.fixture
def week(tmp_path, monkeypatch):
    """12-12 forecast by the bundle's table, 12-13 by the saved v33 files; race J is a jump."""
    saved = {"SED": {D12: _member(D12), D13: _member(D13)}, "KYI": {D12: _member(D12), D13: _member(D13)}}
    found = {D12: _results([("A", 1, [("x", 1, 2.), ("y", 2, 4.)])]),
             D13: _results([("B", 2, [("x", 2, 3.), ("z", 1, 3.)]), ("C", 1, [("y", 1, np.nan), ("w", 2, 1.5)]), ("J", 3, [("q", 1, 2.), ("r", 2, 2.)])])}
    monkeypatch.setattr(runs, "_saved", lambda *a: saved)
    monkeypatch.setattr(runs, "results", lambda raw, day: found[day])
    monkeypatch.setattr(runs, "cards", lambda raw, day: {(r, h): 30. for r, h in zip(found[day].race_id, found[day].horse_id, strict=True)})
    monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    folder = tmp_path / D13.isoformat() / s.DIRT_EXACT_MODEL
    folder.mkdir(parents=True)
    for race, horses in {"B": {"x": .7, "z": .3}, "C": {"y": .5, "w": .5}}.items():
        (folder / f"{race}.json").write_text(json.dumps({"horses": [{"horse_id": h, "win_probability": p, "top3_probability": .9} for h, p in horses.items()]}))
    predicted = pd.DataFrame({"day": pd.Timestamp(D12), "race_id": "A", "horse_id": ["x", "y"], "win_probability": [.5, .5], "top3_probability": .8})
    return SimpleNamespace(saved=saved, found=found, predicted=predicted, root=tmp_path)


def test_each_day_uses_the_table_or_the_saved_v33_and_jumps_are_left_out(week):
    t, missing, files = runs.recent(c.ROOT, dt.date(2026, 12, 1), D13, SEVEN, week.predicted)
    assert t.race_id.tolist() == ["A", "A", "B", "B", "C", "C"] and missing == {} and [f["forecast"] for f in files] == ["bundle", "v33"]
    assert t.gap[:4].tolist() == pytest.approx([np.log(2) / 2, -np.log(2) / 2, -np.log(7 / 3) / 2, np.log(7 / 3) / 2]) and t.gap[4:].isna().all()
    assert t.residual.tolist() == pytest.approx([.2, .2, .1, .1, .1, .1]) and t.level.eq(30).all() and t.trouble.tolist() == [0, 1, 1, 0, 0, 1]
    assert t.finish.tolist() == [.5, -.5, -.5, .5, .5, -.5]


def test_a_day_keeps_what_it_has_and_names_what_it_lacks(week, monkeypatch):
    week.saved["SED"][D19], week.found[D19] = _member(D19), week.found[D12].assign(race_id="D")
    del week.saved["SED"][D13]
    t, missing, _ = runs.recent(c.ROOT, dt.date(2026, 12, 1), D19, SEVEN, week.predicted)
    assert missing == {D13: "NO_RESULTS", D19: "NO_CARD+NO_FORECAST"} and set(t.race_id) == {"A", "D"}
    own = t.loc[t.race_id.eq("D")]
    assert own[["gap", "residual", "level"]].isna().all().all() and own[["finish", "idm", "popularity"]].notna().all().all()
    monkeypatch.setattr(runs, "results", lambda raw, day: (_ for _ in ()).throw(ValueError("broken")))
    assert set(runs.recent(c.ROOT, dt.date(2026, 12, 1), D19, SEVEN, week.predicted)[1].values()) == {"UNREADABLE", "NO_RESULTS"}


# ---------------------------------------------------------------- one race
def _horses(*ids, seed=7):
    n = len(ids)
    win = np.random.default_rng(seed).dirichlet(np.ones(n) * 5)
    p = {S.HEADS[0]: win, **{h: S.keep_sum(np.clip(win * k, 1e-3, .97), np.zeros(n, int), pd.Series({0: min(k, n - .5)})) for h, k in zip(S.HEADS[1:], (2., 3.), strict=True)}}
    return [{"horse_id": h, "horse_number": i + 1, **{k: float(p[k][i]) for k in S.HEADS}} for i, h in enumerate(ids)]


def _gaps(value=.4, reason=None):
    return {"reason": reason, "horses": [{"horse_id": h, **dict.fromkeys(("win", "top3"), 0.0),
                                          **{k: (value if h == "a" else None) for k in bundle.RULE["carry_columns"]}} for h in "abcdefgh"]}


def test_v40_is_v36_moved_by_both_records_and_the_sums_stay():
    table, model = _table(), _model()
    mine = bundle.race_note({"reason": None, "runs": table}, PEOPLE, _gaps(), DEC, model)
    under, parent = _horses(*"abcdefgh"), _horses(*"abcdefgh", seed=9)
    first = mine["horses"][0]
    assert first["win"] - first["pooled_win"] == pytest.approx(.4 * .8) and mine["horses"][1]["win"] == mine["horses"][1]["pooled_win"]
    assert mine["race"] == RACE
    for h in mine["horses"]:  # small moves, so that no order breaks
        h["win"], h["top3"] = h["win"] / 9, h["win"] / 9
    out, stats = bundle.displayed(under, parent, mine)
    assert stats["races_kept_as_parent"] == 0 and out != parent
    for head in S.HEADS:
        assert sum(h[head] for h in out) == pytest.approx(sum(h[head] for h in under), abs=1e-8)
    still = {**mine, "horses": [{**h, "win": 0.0, "top3": 0.0} for h in mine["horses"]]}
    assert bundle.displayed(under, under, still)[0] == under


def test_a_race_without_sources_or_with_a_broken_order_keeps_v38():
    under, parent = _horses(*"abcdefgh"), _horses(*"abcdefgh", seed=9)
    for found, gaps in (({"reason": "X", "runs": _table()}, _gaps()), ({"reason": None, "runs": _table()}, _gaps(reason="Y"))):
        mine = bundle.race_note(found, PEOPLE, gaps, DEC, _model())
        assert mine["reason"] in ("X", "Y") and bundle.displayed(under, parent, mine) == (parent, {"races": 1, "races_kept_as_parent": 1})
    broken = {"reason": None, "horses": [{"horse_id": h, "win": 6.0 * (h == "a"), "top3": -6.0 * (h == "a")} for h in "abcdefgh"]}
    assert bundle.displayed(under, parent, broken)[0] == parent
    with pytest.raises((ValueError, c.AutomationNotReady), match="RUN_POOL_RUNNERS"):
        bundle.displayed(under, parent, {**broken, "horses": broken["horses"][1:]})


def test_no_results_for_three_weeks_gives_a_reason_instead_of_an_error(week):
    week.saved["SED"].clear()
    found = bundle.sources({"runs_through": "2026-11-08"}, _table(), week.predicted, set("abc"), DEC, SEVEN)
    assert found["reason"] and set(found["runs"].horse_id) <= set("abc")


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="RUN_POOL_PUBLISH_FAILED: ArithmeticError"):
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


def test_the_route_is_v38_without_a_record_and_v40_only_over_the_v38_it_names(wired, monkeypatch):
    parent = {"model_version": s.CARRY_STAGE_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-01-01"}
    monkeypatch.setattr(s, "run_pool_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2026-07-01", "valid_until": "2027-01-01"}, DEC, NOW)
    path = s.run_pool_path(c.ROOT, DEC, "active")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(active))
    assert s.release_for(c.ROOT, DEC, now=NOW) == active and s.release_for(c.ROOT, DEC - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.TEXT_STAGE_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_RUN_POOL_PARENT_CHANGED"):
                s.release_for(c.ROOT, DEC, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_files_and_the_confirmed_coefficients(tmp_path):
    folder = c.ROOT / "artifacts/stable-run-pool/staging-v1/2026H2" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    _, model, table, predicted = bundle.load(folder, active, DEC)
    assert table.day.max() < predicted.day.min() and model["weights"] == release._coefficients()
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DEC), (active, dt.date(2027, 1, 5))):
        with pytest.raises(ValueError, match="RUN_POOL_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / bundle.MODEL_FILE).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="RUN_POOL_BINDING"):
        bundle.load(tmp_path, active, DEC)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_run_pool/{n}.py" for n in ("__init__", "runs", "bundle")} <= set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE} and len(set(weight_job.CODE)) == len(weight_job.CODE)


# ---------------------------------------------------------------- v41
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v40 morning, a v37 file and the v39 file made from it."""
    ids, post = [f"{i:010d}" for i in range(8)], "2026-12-26T15:00:00+09:00"
    base = s.artifact_root(c.ROOT) / DEC.isoformat() / bundle.MODEL
    note = c.seal({"race_id": RID, "carry_record_sha": "e" * 64, "reason": None,
                   "horses": [{"horse_id": h, "win": .1 * (i == 0), "top3": .05 * (i == 0)} for i, h in enumerate(ids)]}, "past_record_sha")
    forecast = {"race_id": RID, "release_sha": "0" * 64, "post_at": post, "horses": _horses(*ids), "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "run_pool_parent_for", lambda *a, **k: {"model_version": s.CARRY_STAGE_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "0" * 64})
    for path, v in ((base / f"{RID}.json", forecast), (base / "past" / f"{RID}.json", note),
                    (base / "applied" / f"{RID}.json", c.seal({"forecast_sha": "f" * 64, "parent_forecast_sha": "8" * 64, "under_forecast_sha": "6" * 64,
                                                               "past_record_sha": note["past_record_sha"]}, "applied_sha"))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(v))
    common = {"race_id": RID, "race_date": DEC.isoformat(), "post_at": post, "kept": {"win": 0}}
    v37 = c.seal({**common, "model_version": weight_job.WEIGHT_MODEL, "release_sha": "7" * 64, "parent_forecast_sha": "6" * 64, "horses": _horses(*ids, seed=8)}, "forecast_sha")
    v39 = c.seal({**common, "model_version": weight_job.GAP_MODEL, "release_sha": "9" * 64, "parent_forecast_sha": "8" * 64, "carry_record_sha": "e" * 64,
                  "weight_forecast_sha": v37["forecast_sha"], "horses": _horses(*ids, seed=5)}, "forecast_sha")
    homes = {k: tmp_path / k for k in ("home", "weight_home", "gap_home")}
    for home, v in (("weight_home", v37), ("gap_home", v39)):
        (homes[home] / DEC.isoformat()).mkdir(parents=True)
        (homes[home] / DEC.isoformat() / f"{RID}.json").write_text(json.dumps(v))
    folder, half = tmp_path / "release", {"anchor": "2026-07-01", "valid_until": "2027-01-01"}
    folder.mkdir()
    parts = ({"model": bundle.MODEL, **half, "release_sha": "0" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.GAP_MODEL, **half, "release_sha": "9" * 64, "parent_release_sha": "3" * 64, "weight_model": weight_job.WEIGHT_MODEL, "weight_release_sha": "7" * 64})
    (folder / "manifest.json").write_text(json.dumps(weight_job.manifest(*parts)))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", "written": [], "carried": [], "waiting": {}}

    monkeypatch.setattr(weight_job.below, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DEC, "v37 bundle", release=folder, clock=lambda: dt.datetime.fromisoformat(f"2026-12-26T{at}:00+09:00"), **homes)

    return SimpleNamespace(cycle=cycle, homes=homes, v37=v37, v39=v39, note=note, seen=seen, parts=parts)


def test_v41_is_v37_plus_the_mornings_own_record_and_is_written_once(weighed):
    assert weighed.cycle()["pooled"] == [RID] and weighed.seen == [s.CARRY_STAGE_MODEL]  # v37 and v39 ran over v38
    path = weighed.homes["home"] / DEC.isoformat() / f"{RID}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == bundle.displayed(weighed.v37["horses"], weighed.v39["horses"], weighed.note)[0] != weighed.v39["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["gap_forecast_sha"], made["weight_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v39["forecast_sha"], weighed.v37["forecast_sha"])
    assert weighed.cycle("10:01")["pooled"] == [] and path.read_bytes() == raw


def test_v41_refuses_files_of_another_morning_and_a_race_that_started(weighed):
    assert weighed.cycle("15:00")["pooled"] == []
    path = weighed.homes["gap_home"] / DEC.isoformat() / f"{RID}.json"
    path.write_text(json.dumps(c.seal({**{k: v for k, v in weighed.v39.items() if k != "forecast_sha"}, "parent_forecast_sha": "5" * 64}, "forecast_sha")))
    out = weighed.cycle()
    assert out["pooled"] == [] and out["waiting"][RID] == "WEIGHT_RUNS_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_RUNS_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v40_the_job_is_todays_v39_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.CARRY_STAGE_MODEL})
    assert "pooled" not in weighed.cycle() and weighed.seen == [s.CARRY_STAGE_MODEL] and not weighed.homes["home"].exists()


def test_v41_is_switched_on_only_over_its_own_v40_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-run-pool/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    halves = {h: c.read(staged / h / weight_job.MODEL / "manifest.json") for h in weight_release.HALVES}
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": "jrdb-stable-pl-flat-past-gap-v38"}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {
        "release_sha": halves["2026H2" if day.year == 2026 else "2027H1"]["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_RUNS_V40"):
        weight_release.activate(staged, report, DEC, home=home, now=NOW)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2026, 12, 23), home=home, now=NOW)
    assert list(weight_release.activate(staged, report, DEC, home=home, now=NOW)) == ["2026-12-26", "2027-01-01"]
    on = [(p := weight_release.v37.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2026-12-25", "2026-12-26", "2027-06-30", "2027-07-01")]
    assert on == [None, "2026-07-01", "2027-01-01", None]
    assert weight_release.stop(DEC, home=home, now=NOW) == ["2026-07-01", "2027-01-01"]
    assert weight_release.v37.serving(home, DEC) is None
