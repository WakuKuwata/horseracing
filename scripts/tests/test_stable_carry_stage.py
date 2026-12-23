"""v38 and v39: past market-minus-forecast gaps carried into the next race. Reading, columns, one race, routes and refusals."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import market_carry as study
from scripts.stable_base2007 import second_stage as S
from scripts.stable_carry_stage import bundle, gaps, release, weight_job, weight_release
from scripts.stable_rollover2027 import chain_extension as chain
from scripts.stable_text_stage import text

DEC, NOW = dt.date(2026, 12, 26), dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.UTC)
SEVEN = dt.datetime(2026, 12, 26, 7, 35, tzinfo=s.JST)
D12, D13, D19 = dt.date(2026, 12, 12), dt.date(2026, 12, 13), dt.date(2026, 12, 19)


def _panel(n_days=30, seed=3):
    """Made-up races with everything the study's own columns need."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(n_days):
        day = pd.Timestamp("2026-06-06") + pd.Timedelta(days=7 * i)
        for race in range(2):
            field = rng.choice(40, 8, replace=False)
            p = rng.dirichlet(np.ones(8) * 4)
            for k, h in enumerate(field):
                rows.append((day, f"{i:02d}{race}", f"h{h:02d}", k + 1, f"j{rng.integers(9)}", f"t{rng.integers(6)}", p[k], float(np.round(rng.uniform(1.5, 60), 1))))
    t = pd.DataFrame(rows, columns=["race_date", "race_id", "horse_id", "horse_number", "jockey_id", "trainer_id", "win_probability", "odds"])
    t.loc[t.index[100], "odds"] = np.nan  # that race has no gap
    return t


# ---------------------------------------------------------------- the columns
def test_the_gap_and_the_columns_are_the_studys_race_by_race():
    t = _panel()
    want, value = study.features(t, t.odds.to_numpy()), study.gap(t, t.odds.to_numpy())
    assert np.array_equal(gaps.gap(t.race_id, t.win_probability, t.odds), value, equal_nan=True) and np.isnan(value).sum() == 8
    runs = t.assign(day=t.race_date, gap=value).loc[np.isfinite(value), gaps.FIELDS].reset_index(drop=True)
    for _, g in t.groupby("race_id"):
        got, days = gaps.columns(g.reset_index(drop=True), g.race_date.iloc[0].date(), runs)
        assert np.allclose(got.to_numpy(float), want.loc[g.index].to_numpy(float), rtol=0, atol=1e-6, equal_nan=True)
        assert all(len(d) <= 3 and all(x <= str((g.race_date.iloc[0] - pd.Timedelta(days=7)).date()) for x in d) for d in days)


def test_nothing_later_than_a_week_before_the_race_is_used():
    t = _panel()
    runs = t.assign(day=t.race_date, gap=0.1 * np.arange(len(t))).loc[:, gaps.FIELDS]
    g = t.loc[t.race_id.eq("200")].reset_index(drop=True)
    day = g.race_date.iloc[0].date()
    late = runs.day > pd.Timestamp(day) - pd.Timedelta(days=7)
    assert late.any()
    pd.testing.assert_frame_equal(gaps.columns(g, day, runs)[0], gaps.columns(g, day, runs.assign(gap=runs.gap.where(~late, 99.0)))[0])


# ---------------------------------------------------------------- reading a recent day
def _results(*rows):
    return pd.DataFrame(rows, columns=["race_id", "horse_id", "odds", "jockey_id", "trainer_id"])


def _member(day):
    return SimpleNamespace(day=day, raw=str(day).encode(), raw_sha256="a" * 64, available_at="2026-12-18T10:00:00+09:00")


@pytest.fixture
def week(tmp_path, monkeypatch):
    """Two days of results: 12-12 forecast by the bundle's table, 12-13 by the saved v33 files."""
    saved = {D12: _member(D12), D13: _member(D13)}
    table = {D12: _results(("A", "x", 2.0, "j1", "t1"), ("A", "y", 4.0, "j2", "t1")),
             D13: _results(("B", "x", 3.0, "j1", "t1"), ("B", "z", 3.0, "j2", "t2"), ("C", "y", np.nan, "j1", "t1"), ("C", "w", 1.5, "j2", "t2"))}
    monkeypatch.setattr(text, "_saved", lambda *a: {"SED": dict(saved), "SKB": {}})
    monkeypatch.setattr(gaps, "results", lambda raw, day: table[day])
    monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    folder = tmp_path / D13.isoformat() / s.DIRT_EXACT_MODEL
    folder.mkdir(parents=True)
    for race, horses in {"B": {"x": .7, "z": .3}, "C": {"y": .5, "w": .5}}.items():
        (folder / f"{race}.json").write_text(json.dumps({"horses": [{"horse_id": h, "win_probability": p} for h, p in horses.items()]}))
    predicted = pd.DataFrame({"day": pd.Timestamp(D12), "race_id": "A", "horse_id": ["x", "y"], "win_probability": [.5, .5]})
    return SimpleNamespace(saved=saved, table=table, predicted=predicted, root=tmp_path)


def test_each_day_uses_the_table_or_the_saved_v33_and_a_race_with_a_missing_price_is_left_out(week):
    runs, missing, files = gaps.recent(c.ROOT, dt.date(2026, 12, 1), D13, SEVEN, week.predicted)
    assert runs.race_id.tolist() == ["A", "A", "B", "B"] and missing == {}
    assert runs.gap.tolist() == pytest.approx([np.log(2) / 2, -np.log(2) / 2, -np.log(7 / 3) / 2, np.log(7 / 3) / 2])
    assert [(f["forecast"], f["races"], f["races_used"]) for f in files] == [("bundle", 1, 1), ("v33", 2, 1)]
    assert runs.jockey_id.tolist() == ["j1", "j2", "j1", "j2"]


def test_a_day_without_results_or_without_a_forecast_is_named_and_the_rest_is_used(week, monkeypatch):
    week.saved[D19] = _member(D19)
    del week.saved[D13]
    runs, missing, _ = gaps.recent(c.ROOT, dt.date(2026, 12, 1), D19, SEVEN, week.predicted)
    assert missing == {D13: "NO_RESULTS", D19: "NO_FORECAST"} and set(runs.race_id) == {"A"}
    del week.saved[D19]
    week.saved[D13] = _member(D13)
    monkeypatch.setattr(gaps, "results", lambda raw, day: (_ for _ in ()).throw(ValueError("broken")))
    assert gaps.recent(c.ROOT, dt.date(2026, 12, 1), D13, SEVEN, week.predicted)[1] == {D12: "UNREADABLE", D13: "UNREADABLE"}


def test_no_results_for_three_weeks_keeps_the_whole_day_at_v36_with_a_reason(week):
    week.saved.clear()
    record = {"runs_through": "2026-11-01"}
    runs = pd.DataFrame({"day": [pd.Timestamp("2026-11-01")], "race_id": "0", "horse_id": "x", "jockey_id": "j1", "trainer_id": "t1", "gap": .4})
    found = bundle.sources(record, runs, week.predicted, DEC, SEVEN)
    people = pd.DataFrame({"horse_id": ["x", "y"], "jockey_id": "j1", "trainer_id": "t1"})
    mine, now = bundle.race_carry(found, people, DEC), _horses("x", "y")
    assert found["reason"] == mine["reason"] and mine["reason"] and bundle.displayed(now, mine)[0] == now


# ---------------------------------------------------------------- one race
def _horses(*ids, seed=7):
    n = len(ids)
    win = np.random.default_rng(seed).dirichlet(np.ones(n) * 5)
    p = {S.HEADS[0]: win, **{h: S.keep_sum(np.clip(win * k, 1e-3, .97), np.zeros(n, int), pd.Series({0: min(k, n - .5)})) for h, k in zip(S.HEADS[1:], (2., 3.), strict=True)}}
    return [{"horse_id": h, "horse_number": i + 1, **{k: float(p[k][i]) for k in S.HEADS}} for i, h in enumerate(ids)]


def _found(gap=.8):
    return {"reason": None, "missing": {}, "files": [], "runs": pd.DataFrame({
        "day": pd.Timestamp(D13), "race_id": "0", "horse_id": ["a", "b"], "jockey_id": ["j1", "j2"], "trainer_id": ["t1", "t2"], "gap": [gap, -gap]})}


PEOPLE = pd.DataFrame({"horse_id": list("abcdefgh"), "jockey_id": ["j9"] * 8, "trainer_id": ["t9"] * 8})


def test_a_horse_the_market_liked_more_than_the_forecast_goes_up_and_the_sums_stay():
    mine, now = bundle.race_carry(_found(), PEOPLE, DEC), _horses(*"abcdefgh")
    by = {h["horse_id"]: h for h in mine["horses"]}
    assert by["a"]["runs"] == [str(D13)] and by["a"]["mc_last"] == pytest.approx(.8) and by["c"]["mc_last"] is None and by["c"]["win"] == 0
    out, stats = bundle.displayed(now, mine)
    assert stats["races_kept_as_parent"] == 0
    for head, total in zip(S.HEADS, (1, 2, 3), strict=True):
        assert out[0][head] > now[0][head] and out[1][head] < now[1][head] and sum(h[head] for h in out) == pytest.approx(total, abs=1e-8)
    assert all({k: v for k, v in a.items() if k not in S.HEADS} == {k: v for k, v in b.items() if k not in S.HEADS} for a, b in zip(out, now, strict=True))
    assert bundle.displayed(now, bundle.race_carry(_found(0.0), PEOPLE, DEC))[0] == now  # nothing known: bit for bit v36


def test_the_weights_are_the_confirmed_ones():
    fixed = json.loads((c.ROOT / "docs/validation-ledger/market-carry-confirm-2012-2018-2026.json").read_text())["carry_weights"]
    assert bundle.WEIGHTS == {"win": fixed["win"], "top3": fixed["place"]}
    assert (gaps.COLUMNS, gaps.WINDOW, gaps.SHRINK) == (study.COLUMNS, study.WINDOW, study.SHRINK)


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="CARRY_STAGE_PUBLISH_FAILED: ArithmeticError"):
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


def test_the_route_is_v36_without_a_record_and_v38_only_over_the_v36_it_names(wired, monkeypatch):
    parent = {"model_version": s.TEXT_STAGE_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-01-01"}
    monkeypatch.setattr(s, "carry_stage_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2026-07-01", "valid_until": "2027-01-01"}, DEC, NOW)
    path = s.carry_stage_path(c.ROOT, DEC, "active")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(active))
    assert s.release_for(c.ROOT, DEC, now=NOW) == active and s.release_for(c.ROOT, DEC - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.PLACE_STAGE_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_CARRY_STAGE_PARENT_CHANGED"):
                s.release_for(c.ROOT, DEC, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_and_files(tmp_path):
    folder = c.ROOT / "artifacts/stable-carry-stage/staging-v1/2026H2" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    _, runs, predicted = bundle.load(folder, active, DEC)
    assert runs.day.max() < predicted.day.min()
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DEC), (active, dt.date(2027, 1, 5))):
        with pytest.raises(ValueError, match="CARRY_STAGE_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / bundle.PREDICTED_FILE).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="CARRY_STAGE_BINDING"):
        bundle.load(tmp_path, active, DEC)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_carry_stage/{n}.py" for n in ("__init__", "gaps", "bundle")} <= set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE}


# ---------------------------------------------------------------- v39
@pytest.fixture
def weighed(wired, tmp_path, monkeypatch):
    """One race with a v38 morning and a v37 file, both over the same v36 forecast."""
    ids, race = [f"{i:010d}" for i in range(8)], "202606010101"
    morning, value = _horses(*ids), _horses(*ids, seed=8)
    base = s.artifact_root(c.ROOT) / DEC.isoformat() / bundle.MODEL
    note = bundle.race_carry(_found(), PEOPLE.assign(horse_id=ids), DEC)
    note["horses"][0].update(win=.2, top3=.1)
    note = c.seal({"race_id": race, **note}, "carry_record_sha")
    post = "2026-12-26T15:00:00+09:00"
    forecast = {"race_id": race, "release_sha": "8" * 64, "post_at": post, "horses": morning, "forecast_sha": "f" * 64}
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    monkeypatch.setattr(s, "validate_forecast", lambda *a, **k: None)
    monkeypatch.setattr(s, "carry_stage_parent_for", lambda *a, **k: {"model_version": s.TEXT_STAGE_MODEL})
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": bundle.MODEL, "release_sha": "8" * 64})
    for path, v in ((base / f"{race}.json", forecast), (base / "carry" / f"{race}.json", note),
                    (base / "applied" / f"{race}.json", c.seal({"forecast_sha": "f" * 64, "parent_forecast_sha": "6" * 64, "carry_record_sha": note["carry_record_sha"]}, "applied_sha"))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(v))
    v37 = c.seal({"model_version": weight_job.WEIGHT_MODEL, "release_sha": "7" * 64, "race_id": race, "race_date": DEC.isoformat(), "post_at": post,
                  "parent_model": bundle.PARENT_MODEL, "parent_forecast_sha": "6" * 64, "kept": {"win": 0, "place": 0, "text": 0}, "horses": value}, "forecast_sha")
    home, below, folder = tmp_path / "v39", tmp_path / "v37", tmp_path / "release"
    (below / DEC.isoformat()).mkdir(parents=True)
    (below / DEC.isoformat() / f"{race}.json").write_text(json.dumps(v37))
    folder.mkdir()
    parts = ({"model": bundle.MODEL, "anchor": "2026-07-01", "valid_until": "2027-01-01", "release_sha": "8" * 64, "parent_release_sha": "3" * 64},
             {"model": weight_job.WEIGHT_MODEL, "anchor": "2026-07-01", "valid_until": "2027-01-01", "release_sha": "7" * 64, "parent_release_sha": "3" * 64})
    (folder / "manifest.json").write_text(json.dumps(weight_job.manifest(*parts)))
    seen = []

    def before(day, asked, **kwargs):
        seen.append(s.release_for(c.ROOT, day, now=NOW)["model_version"])
        return {"status": "READY", "written": [], "waiting": {}}

    monkeypatch.setattr(weight_job.weight_job, "cycle", before)

    def cycle(at="10:00"):
        return weight_job.cycle(DEC, "v37 bundle", home=home, weight_home=below, release=folder, clock=lambda: dt.datetime.fromisoformat(f"2026-12-26T{at}:00+09:00"))

    return SimpleNamespace(cycle=cycle, home=home, below=below, race=race, v37=v37, note=note, seen=seen, parts=parts)


def test_v39_is_v37_plus_the_mornings_own_carry_record_and_is_written_once(weighed):
    assert weighed.cycle()["carried"] == [weighed.race] and weighed.seen == [s.TEXT_STAGE_MODEL]  # v37 ran over v36
    path = weighed.home / DEC.isoformat() / f"{weighed.race}.json"
    made, raw = c.sealed(c.read(path), "forecast_sha"), path.read_bytes()
    assert made["horses"] == bundle.displayed(weighed.v37["horses"], weighed.note)[0] != weighed.v37["horses"]
    assert (made["model_version"], made["parent_model"], made["parent_forecast_sha"], made["weight_forecast_sha"]) == (
        weight_job.MODEL, bundle.MODEL, "f" * 64, weighed.v37["forecast_sha"])
    assert weighed.cycle("10:01")["carried"] == [] and path.read_bytes() == raw


def test_v39_refuses_a_v37_of_another_morning_and_a_race_that_started(weighed):
    assert weighed.cycle("15:00")["carried"] == []
    path = weighed.below / DEC.isoformat() / f"{weighed.race}.json"
    path.write_text(json.dumps(c.seal({**{k: v for k, v in weighed.v37.items() if k != "forecast_sha"}, "parent_forecast_sha": "5" * 64}, "forecast_sha")))
    out = weighed.cycle()
    assert out["carried"] == [] and out["waiting"][weighed.race] == "WEIGHT_CARRY_CHAIN"
    with pytest.raises(ValueError, match="WEIGHT_CARRY_PARENTS"):
        weight_job.manifest(weighed.parts[0], {**weighed.parts[1], "parent_release_sha": "4" * 64})


def test_without_v38_the_job_is_todays_v37_job(weighed, monkeypatch):
    monkeypatch.setattr(s, "release_for", lambda *a, **k: {"model_version": s.TEXT_STAGE_MODEL})
    assert "carried" not in weighed.cycle() and weighed.seen == [s.TEXT_STAGE_MODEL] and not weighed.home.exists()


def test_v39_is_switched_on_only_over_its_own_v38_and_off_on_any_day(tmp_path, monkeypatch):
    staged = c.ROOT / "artifacts/stable-carry-stage/weight-staging-v1"
    if not staged.exists():
        pytest.skip("staged bundles are local only")
    halves = {h: c.read(staged / h / weight_job.MODEL / "manifest.json") for h in weight_release.HALVES}
    report, home = tmp_path / "preflight.json", tmp_path / "home"
    c.write(report, c.seal({"tools": weight_release._tools(), "staged": weight_release._staged(staged)}, "report_sha"), immutable=True)
    serving = {"model_version": s.TEXT_STAGE_MODEL}
    monkeypatch.setattr(s, "release_for", lambda root, day, now: {
        "release_sha": halves["2026H2" if day.year == 2026 else "2027H1"]["parent_release_sha"], **serving})
    with pytest.raises(c.AutomationNotReady, match="WEIGHT_CARRY_V38"):
        weight_release.activate(staged, report, DEC, home=home, now=NOW)
    serving["model_version"] = bundle.MODEL
    with pytest.raises(c.AutomationNotReady, match="EFFECTIVE_DATE"):
        weight_release.activate(staged, report, dt.date(2026, 12, 23), home=home, now=NOW)
    assert list(weight_release.activate(staged, report, DEC, home=home, now=NOW)) == ["2026-12-26", "2027-01-01"]
    on = [(p := weight_job.weight_job.serving(home, dt.date.fromisoformat(d))) and p.name for d in ("2026-12-25", "2026-12-26", "2027-06-30", "2027-07-01")]
    assert on == [None, "2026-07-01", "2027-01-01", None]
    assert weight_release.stop(DEC, home=home, now=NOW) == ["2026-07-01", "2027-01-01"]
    assert weight_job.weight_job.serving(home, DEC) is None
