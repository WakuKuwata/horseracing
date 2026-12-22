"""v35: v34 with top 2 / top 3 moved by their own stages. Formula, records, routes and refusals."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import second_stage as S
from scripts.stable_place_stage import bundle, formula, release
from scripts.stable_rollover2027 import chain_extension as chain

DEC, NOW = dt.date(2026, 12, 26), dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.UTC)
W34 = dict(zip(S.HEADS, (1.0, 0.8, 0.8), strict=True))
OFF = {k: {"a": 0.8, "b": 0.0} for k in formula.PLACE}


def _field(n, seed=0, race="R"):
    rng = np.random.default_rng(seed)
    win = rng.dirichlet(np.ones(n) * 5)
    base = pd.DataFrame({"race_id": race, S.HEADS[0]: win})
    for head, total in zip(S.HEADS[1:], (2, 3), strict=True):
        base[head] = S.keep_sum(np.clip(win * total, 1e-3, .97), np.zeros(n, int), pd.Series({0: float(total)}))
    score = {k: rng.normal(0, .08, n) for k in ("win", *formula.PLACE)}
    score["win"] -= score["win"].mean()
    return base, S.apply(base, score["win"], W34)[0], score


# ---------------------------------------------------------------- the formula
def test_v34s_own_weights_give_v34_back_bit_for_bit():
    base, now, score = _field(12)
    out, _ = formula.apply(base, now, score, OFF)
    assert (out.to_numpy() == now[list(S.HEADS)].to_numpy()).all()


@pytest.mark.parametrize("n", [5, 9, 18])
def test_win_stays_sums_stay_and_the_order_holds(n):
    base, now, score = _field(n, n)
    out, _ = formula.apply(base, now, score, bundle.MIX)
    assert (out[S.HEADS[0]].to_numpy() == now[S.HEADS[0]].to_numpy()).all()
    assert np.allclose(out.sum(), [1, 2, 3], rtol=0, atol=1e-8)
    assert (out[S.HEADS[0]] <= out[S.HEADS[1]]).all() and (out[S.HEADS[1]] <= out[S.HEADS[2]]).all()
    assert np.abs(out[S.HEADS[2]] - now[S.HEADS[2]]).max() > 1e-3


def test_a_race_whose_order_would_break_keeps_v34_and_the_others_move():
    a, b = _field(8, 1, "A"), _field(8, 2, "B")
    base, now = pd.concat([a[0], b[0]], ignore_index=True), pd.concat([a[1], b[1]], ignore_index=True)
    score = {k: np.r_[a[2][k], b[2][k]] for k in a[2]}
    score["top2"][np.argmax(a[0][S.HEADS[0]])] = -30  # the favourite could not be second
    out, stats = formula.apply(base, now, score, bundle.MIX)
    assert stats == {"races": 2, "races_kept_as_parent": 1}
    assert (out.iloc[:8].to_numpy() == now.iloc[:8][list(S.HEADS)].to_numpy()).all() and (out.iloc[8:] != now.iloc[8:][list(S.HEADS)]).any().any()


def test_values_of_exactly_one_stay_and_equal_place_heads_stay_equal():
    base, now, score = _field(6, 3)
    base[S.HEADS[2]] = base[S.HEADS[1]]
    now = S.apply(base, score["win"], W34)[0]
    out, _ = formula.apply(base, now, score, bundle.MIX)
    assert (out[S.HEADS[1]] == out[S.HEADS[2]]).all()
    base, _, score = _field(3, 4)
    base[S.HEADS[2]] = 1.0  # three runners
    out, _ = formula.apply(base, S.apply(base, score["win"], W34)[0], score, bundle.MIX)
    assert (out[S.HEADS[2]] == 1.0).all()


# ---------------------------------------------------------------- one race of the serving path
def test_displayed_matches_horses_by_id_and_refuses_another_field():
    base, now, score = _field(8, 5)
    ids = [f"h{i}" for i in range(8)]
    below = [{"horse_id": h, "horse_number": i + 1, **base.loc[i, list(S.HEADS)]} for i, h in enumerate(ids)]
    v34 = [{"horse_id": h, "horse_number": i + 1, **now.loc[i, list(S.HEADS)]} for i, h in enumerate(ids)]
    stage = [{"horse_id": h, "stage_score": score["win"][i]} for i, h in enumerate(ids)]
    place = [{"horse_id": h, "top2": score["top2"][i], "top3": score["top3"][i]} for i, h in enumerate(ids)]
    out, _ = bundle.displayed({"mix": bundle.MIX}, below, v34, stage[::-1], place[::-1])  # the records' own order does not matter
    want, _ = formula.apply(base, now, score, bundle.MIX)
    assert np.allclose([[h[k] for k in S.HEADS] for h in out], want.to_numpy(), rtol=0, atol=1e-12)
    assert [(h["horse_id"], h["horse_number"]) for h in out] == [(h["horse_id"], h["horse_number"]) for h in v34]
    for bad in ((below[1:], v34, stage, place), (below, v34, stage[1:], place), (below, v34, stage, [*place[1:], {**place[0], "horse_id": "x"}])):
        with pytest.raises(Exception, match="PLACE_STAGE_(FIELD|RUNNERS)"):
            bundle.displayed({"mix": bundle.MIX}, *bad)


def test_capture_only_listens_and_restores(monkeypatch):
    rows = pd.DataFrame({"a": [1.0]})
    monkeypatch.setattr(bundle.stage_release, "scores", lambda *a: ("table", rows, "proof"))
    before, seen = bundle.stage_release.scores, []
    with bundle.capture(seen):
        out = bundle.stage_release.scores(1, 2)
    assert out[1] is rows and seen[0] is not rows and seen[0].equals(rows) and bundle.stage_release.scores is before


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="PLACE_STAGE_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DEC, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- a morning whose stage failed
def test_only_races_with_v33_and_a_missing_stage_wait_and_the_first_cutoff_comes_back(wired, monkeypatch):
    ids = {"DONE": "202606010101", "A": "202606010102", "B": "202606010103", "RUN": "202606010104"}

    def save(model, race, post="2026-12-26T15:00:00+09:00", as_of="2026-12-26T07:35:00+09:00"):
        path = s.forecast_path(c.ROOT, DEC, ids[race], model=model)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"post_at": post, "input_as_of": as_of}))

    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    serving = {"model_version": s.PLACE_STAGE_MODEL}
    monkeypatch.setattr(s, "release_for", lambda *a, **k: serving)
    nine = dt.datetime(2026, 12, 26, 9, tzinfo=s.JST)
    assert bundle.waiting(c.ROOT, DEC, nine) == {} and bundle.retry_cutoff(c.ROOT, DEC, nine, nine) == nine
    for model in (s.DIRT_EXACT_MODEL, s.OUTCOME_STAGE_MODEL, s.PLACE_STAGE_MODEL):
        save(model, "DONE")
    save(s.DIRT_EXACT_MODEL, "A")
    save(s.DIRT_EXACT_MODEL, "B"), save(s.OUTCOME_STAGE_MODEL, "B")
    save(s.DIRT_EXACT_MODEL, "RUN", post="2026-12-26T08:59:00+09:00")
    assert set(bundle.waiting(c.ROOT, DEC, nine)) == {ids["A"], ids["B"]}
    assert bundle.retry_cutoff(c.ROOT, DEC, nine, nine) == nine.replace(hour=7, minute=35)
    serving["model_version"] = s.OUTCOME_STAGE_MODEL  # v34 alone: only its own gap
    assert set(bundle.waiting(c.ROOT, DEC, nine)) == {ids["A"]}
    serving["model_version"] = s.DIRT_EXACT_MODEL
    assert bundle.waiting(c.ROOT, DEC, nine) == {}
    serving["model_version"] = s.PLACE_STAGE_MODEL
    save(s.DIRT_EXACT_MODEL, "A", as_of="2026-12-26T08:00:00+09:00")  # two different first runs: no common cutoff
    assert bundle.retry_cutoff(c.ROOT, DEC, nine, nine) == nine


# ---------------------------------------------------------------- routes and records
@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
        yield tmp_path


def _active():
    return chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                         "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2026-07-01", "valid_until": "2027-01-01"}, DEC, NOW)


def test_the_route_is_v34_without_a_record_and_v35_only_over_the_v34_it_names(wired, monkeypatch):
    parent = {"model_version": s.OUTCOME_STAGE_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-01-01"}
    monkeypatch.setattr(s, "place_stage_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) is parent
    path, active = s.place_stage_path(c.ROOT, DEC, "active"), _active()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(active))
    assert s.release_for(c.ROOT, DEC, now=NOW) == active
    assert s.release_for(c.ROOT, DEC - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.DIRT_EXACT_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_PLACE_STAGE_PARENT_CHANGED"):
                s.release_for(c.ROOT, DEC, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_and_files(tmp_path):
    folder = c.ROOT / "artifacts/stable-place-stage/staging-v1/2026H2" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    bundle.load(folder, active, DEC)
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DEC), (active, dt.date(2027, 1, 5))):
        with pytest.raises(Exception, match="PLACE_STAGE_BINDING"):
            bundle.load(folder, bad, day)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / "top2.txt").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(Exception, match="PLACE_STAGE_BINDING"):
        bundle.load(tmp_path, active, DEC)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_place_stage/{n}.py" for n in ("__init__", "formula", "bundle")} <= set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE}
