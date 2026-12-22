"""v36: v35 moved by the comments on each runner's last three runs. Text, formula, weekly files, routes and refusals."""

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as s

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import second_stage as S
from scripts.stable_text_stage import bundle, formula, release, text
from scripts.stable_rollover2027 import chain_extension as chain

DEC, NOW = dt.date(2026, 12, 26), dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.UTC)
SEVEN = dt.datetime(2026, 12, 26, 7, 35, tzinfo=s.JST)
D13, D19, D20 = dt.date(2026, 12, 13), dt.date(2026, 12, 19), dt.date(2026, 12, 20)


def _field(n, seed=0, race="R"):
    rng = np.random.default_rng(seed)
    win = rng.dirichlet(np.ones(n) * 5)
    base = pd.DataFrame({"race_id": race, S.HEADS[0]: win})
    for head, total in zip(S.HEADS[1:], (2, 3), strict=True):
        base[head] = S.keep_sum(np.clip(win * total, 1e-3, .97), np.zeros(n, int), pd.Series({0: float(total)}))
    return base, {k: rng.normal(0, .3, n) for k in text.LABELS}


def _line(kind, day, blood, horse_number=1, comment="", codes=""):
    """One made-up record; nothing of the supplier's is in this file."""
    size = {"SKB": text.RECORD, "SED": text.SED_RECORD}[kind]
    line = bytearray(b" " * size)
    line[:10] = b"06265701%02d" % horse_number
    line[10:18] = blood.encode()
    line[18:26] = day.strftime("%Y%m%d").encode()
    if kind == "SKB":
        raw = comment.encode("cp932")
        line[233:233 + len(raw)] = raw
        line[26:26 + len(codes)] = codes.encode()
    line += b"\r\n"
    return bytes(line)


def _member(kind, day, *lines, at="2026-12-25T10:00:00+09:00"):
    return SimpleNamespace(kind=kind, day=day, raw=b"".join(lines), available_at=at, raw_sha256=kind + str(day), source_id=at)


@pytest.fixture
def saved(monkeypatch):
    kept = []
    monkeypatch.setattr(text.candidate_sources, "archive_members", lambda *a, **k: [("x", list(kept))])
    return kept


# ---------------------------------------------------------------- the formula
def test_weight_zero_and_equal_scores_give_v35_back_bit_for_bit():
    base, score = _field(12)
    for sc, w in ((score, 0.0), ({k: np.full(12, .3) for k in score}, 0.5)):
        out, stats = formula.apply(base, sc, w)
        assert (out.to_numpy() == base[list(S.HEADS)].to_numpy()).all() and stats["races_kept_as_parent"] == 0


@pytest.mark.parametrize("n", [5, 9, 18])
def test_sums_stay_the_order_holds_and_a_better_comment_raises_all_three(n):
    base, _ = _field(n, n)
    score = {k: np.r_[0.4, np.zeros(n - 1)] for k in text.LABELS}
    out, _ = formula.apply(base, score, bundle.WEIGHT)
    assert np.allclose(out.sum(), [1, 2, 3], rtol=0, atol=1e-8)
    assert (out[S.HEADS[0]] <= out[S.HEADS[1]]).all() and (out[S.HEADS[1]] <= out[S.HEADS[2]]).all()
    assert (out.iloc[0] > base.loc[0, list(S.HEADS)]).all() and (out.iloc[1:] < base.loc[1:, list(S.HEADS)]).all().all()


def test_a_race_whose_order_would_break_keeps_v35_and_the_others_move():
    a, b = _field(8, 1, "A"), _field(8, 2, "B")
    base = pd.concat([a[0], b[0]], ignore_index=True)
    score = {k: np.r_[a[1][k], b[1][k]] for k in a[1]}
    score["win"][0], score["top3"][0] = 12, -12
    out, stats = formula.apply(base, score, 0.5)
    want = base[list(S.HEADS)].to_numpy()
    assert stats == {"races": 2, "races_kept_as_parent": 1}
    assert (out.to_numpy()[:8] == want[:8]).all() and (out.to_numpy()[8:] != want[8:]).any()


def test_values_of_exactly_one_stay_and_equal_place_heads_stay_equal():
    base, score = _field(3, 4)
    base[S.HEADS[2]] = 1.0
    assert (formula.apply(base, score, .5)[0][S.HEADS[2]] == 1.0).all()
    base, score = _field(6, 3)
    base[S.HEADS[2]] = base[S.HEADS[1]]
    out, _ = formula.apply(base, score, .5)
    assert (out[S.HEADS[1]] == out[S.HEADS[2]]).all()


# ---------------------------------------------------------------- reading
def test_the_reader_and_the_pieces_of_text_are_the_studys():
    from scripts.stable_base2007 import skb_text

    raw = _line("SKB", D13, "23104567", 1, "出遅れ 後方〇", "101") + _line("SKB", D13, "23104568", 2)
    mine, theirs = pd.DataFrame(text.decode(raw, D13)), pd.DataFrame(skb_text.decode(raw, D13))
    assert mine.race.tolist() == ["出遅れ後方○", ""] and mine.codes.tolist() == ["cs101", ""]
    assert (mine[["race_id", "horse_id", "paddock", "leg", "race", "codes"]] == theirs[["race_id", "horse_id", "paddock", "leg", "race", "codes"]]).all().all()
    assert (text.vectors(mine) != skb_text.vectors(theirs)).nnz == 0


def test_only_runs_a_week_old_count_and_at_most_three():
    days = ["2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01", "2026-12-19", "2026-12-20"]
    runs = pd.DataFrame({"horse_id": "h", "day": pd.to_datetime(days), "race_id": days})
    assert text.past(["h", "new"], DEC, runs) == {"h": [4, 3, 2], "new": []}
    assert text.past(["h"], dt.date(2026, 12, 27), runs) == {"h": [5, 4, 3]}


def test_a_day_with_results_but_no_comments_names_its_runners(saved):
    saved += [_member("SED", D19, _line("SED", D19, "23104567")), _member("SED", D20, _line("SED", D20, "23104568")),
              _member("SKB", D20, _line("SKB", D20, "23104568", comment="好位"))]
    rows, missing, files = text.recent(c.ROOT, D13, D20, SEVEN)
    assert rows.horse_id.tolist() == ["2023104568"] and [f["day"] for f in files] == ["2026-12-20"]
    assert missing == {D19: {"reason": "NOT_DELIVERED", "horses": ["2023104567"]}}
    saved.append(_member("SKB", D19, _line("SKB", D19, "23104567"), at="2026-12-26T19:30:00+09:00"))  # that evening
    assert set(text.recent(c.ROOT, D13, D20, SEVEN)[1]) == {D19}
    assert text.recent(c.ROOT, D13, D20, SEVEN + dt.timedelta(days=1))[1] == {}
    saved.append(_member("SKB", D19, b"broken\r\n"))
    assert text.recent(c.ROOT, D13, D20, SEVEN)[1][D19]["reason"] == "UNREADABLE"


def test_no_results_for_three_weeks_means_the_collector_stopped(saved):
    with pytest.raises(ValueError, match="TEXT_STAGE_COLLECTOR_STOPPED"):
        text.recent(c.ROOT, dt.date(2026, 11, 8), D20, SEVEN)
    saved.append(_member("SKB", D20, _line("SKB", D20, "23104568")))
    assert len(text.recent(c.ROOT, dt.date(2026, 11, 8), D20, SEVEN)[0]) == 1


# ---------------------------------------------------------------- one race of the serving path
WEIGHTS = (np.r_[np.full(3 * 2**16, .1), np.zeros(2**13)], np.full(3 * 2**16 + 2**13, -.1))
RECORD = {"runs_through": "2026-12-13", "intercepts": {"win": 0.0, "top3": 0.0}}
RUNS = pd.DataFrame({"horse_id": ["a", "a", "b"], "day": pd.to_datetime(["2026-11-01", "2026-12-13", "2026-12-06"]),
                     "race_id": ["1", "2", "3"], "win": [.2, .4, -.1], "top3": [.1, .1, -.3]})


def _horses(*ids):
    p = _field(len(ids), 7)[0]
    return [{"horse_id": h, "horse_number": i + 1, **p.loc[i, list(S.HEADS)]} for i, h in enumerate(ids)]


def test_a_missing_day_holds_back_only_the_races_of_its_runners(saved):
    saved += [_member("SED", D19, _line("SED", D19, "23104567")), _member("SED", D20, _line("SED", D20, "23104568")),
              _member("SKB", D20, _line("SKB", D20, "23104568", comment="好位から抜け出す"))]
    found = bundle.sources(RECORD, np.stack(WEIGHTS), RUNS, dt.date(2026, 12, 27), SEVEN + dt.timedelta(days=1))
    assert found["reason"] is None and len(found["runs"]) == 4
    held = bundle.race_text(found, ["a", "2023104567", "b"], dt.date(2026, 12, 27))
    assert held["reason"] == "COMMENTS_MISSING" and held["waiting_for"] == {"2026-12-19": ["2023104567"]}
    now = _horses("a", "2023104567", "b")
    assert bundle.displayed(.5, now, held)[0] == now
    moved = bundle.race_text(found, ["a", "2023104568", "new"], dt.date(2026, 12, 27))
    by = {h["horse_id"]: h for h in moved["horses"]}
    assert moved["reason"] is None and by["a"]["win"] == pytest.approx(.3) and by["a"]["runs"] == ["2026-12-13", "2026-11-01"]
    assert by["2023104568"]["runs"] == ["2026-12-20"] and by["2023104568"]["win"] > 0 and by["new"]["win"] == 0
    now = _horses("a", "2023104568", "new")
    out, _ = bundle.displayed(.5, now, {**moved, "horses": moved["horses"][::-1]})  # the record's own order does not matter
    want, _ = formula.apply(pd.DataFrame(now).assign(race_id="r"), {k: [by[h["horse_id"]][k] for h in now] for k in text.LABELS}, .5)
    assert [[h[k] for k in S.HEADS] for h in out] == want.to_numpy().tolist()
    with pytest.raises(ValueError, match="TEXT_STAGE_RUNNERS"):
        bundle.displayed(.5, now[1:], moved)


def test_unreadable_weekly_sources_leave_the_whole_day_at_v35_with_a_reason(monkeypatch):
    monkeypatch.setattr(text.candidate_sources, "archive_members", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    found = bundle.sources(RECORD, np.stack(WEIGHTS), RUNS, DEC, SEVEN)
    mine, now = bundle.race_text(found, ["a", "b", "z"], DEC), _horses("a", "b", "z")
    assert found["reason"] and mine["reason"] == found["reason"] and bundle.displayed(.5, now, mine)[0] == now


def test_the_parent_is_published_first_and_a_failure_is_reported(monkeypatch):
    done = []
    monkeypatch.setattr(bundle, "publish", lambda *a, **k: (_ for _ in ()).throw(ArithmeticError("x")))
    with pytest.raises(RuntimeError, match="TEXT_STAGE_PUBLISH_FAILED: ArithmeticError"):
        bundle.publish_through(lambda: done.append(1) or {"status": "OK", "races_written": 3}, c.ROOT, {}, {}, DEC, clock=lambda: NOW)
    assert done == [1]


# ---------------------------------------------------------------- routes and records
@pytest.fixture
def wired(tmp_path, monkeypatch):
    with release.wiring():
        monkeypatch.setattr(s, "artifact_root", lambda _: tmp_path)
        yield tmp_path


def test_a_race_waits_while_any_version_up_to_the_serving_one_is_missing(wired, monkeypatch):
    races = {m: f"20260601010{i}" for i, m in enumerate(("none", *bundle.ABOVE))}
    order = (s.DIRT_EXACT_MODEL, *bundle.ABOVE)
    for last, race in races.items():  # written up to `last`
        for model in order[:1 if last == "none" else order.index(last) + 1]:
            path = s.forecast_path(c.ROOT, DEC, race, model=model)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"post_at": "2026-12-26T15:00:00+09:00", "input_as_of": SEVEN.isoformat()}))
    monkeypatch.setattr(s, "read_forecast", lambda path, *a, **k: json.loads(path.read_text()))
    serving, nine = {}, SEVEN.replace(hour=9, minute=0)
    monkeypatch.setattr(s, "release_for", lambda *a, **k: serving)
    for model, left in ((s.TEXT_STAGE_MODEL, 3), (s.PLACE_STAGE_MODEL, 2), (s.OUTCOME_STAGE_MODEL, 1), (s.DIRT_EXACT_MODEL, 0)):
        serving["model_version"] = model
        assert len(bundle.waiting(c.ROOT, DEC, nine)) == left
        assert bundle.retry_cutoff(c.ROOT, DEC, nine, nine) == (SEVEN if left else nine)


def test_the_route_is_v35_without_a_record_and_v36_only_over_the_v35_it_names(wired, monkeypatch):
    parent = {"model_version": s.PLACE_STAGE_MODEL, "release_sha": "a" * 64, "base_release_sha": "b" * 64, "valid_until": "2027-01-01"}
    monkeypatch.setattr(s, "text_stage_parent_for", lambda *a, **k: parent)
    assert s.release_for(c.ROOT, DEC, now=NOW) is parent
    active = chain.marker({"model": bundle.MODEL, "parent_model": bundle.PARENT_MODEL, "parent_release_sha": "a" * 64,
                           "base_release_sha": "b" * 64, "release_sha": "c" * 64, "anchor": "2026-07-01", "valid_until": "2027-01-01"}, DEC, NOW)
    path = s.text_stage_path(c.ROOT, DEC, "active")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(active))
    assert s.release_for(c.ROOT, DEC, now=NOW) == active
    assert s.release_for(c.ROOT, DEC - dt.timedelta(days=1), now=NOW) is parent
    for key, value in (("release_sha", "d" * 64), ("model_version", s.OUTCOME_STAGE_MODEL)):
        with monkeypatch.context() as m:
            m.setitem(parent, key, value)
            with pytest.raises(ValueError, match="STABLE_TEXT_STAGE_PARENT_CHANGED"):
                s.release_for(c.ROOT, DEC, now=NOW)


def test_the_staged_bundle_binds_its_parent_window_files_and_text_library(tmp_path, monkeypatch):
    folder = c.ROOT / "artifacts/stable-text-stage/staging-v1/2026H2" / bundle.MODEL
    if not folder.exists():
        pytest.skip("staged bundle is local only")
    record = c.read(folder / "manifest.json")
    active = {k: record[k] for k in bundle.BIND}
    bundle.load(folder, active, DEC)
    for bad, day in (({**active, "parent_release_sha": "0" * 64}, DEC), (active, dt.date(2027, 1, 5))):
        with pytest.raises(ValueError, match="TEXT_STAGE_BINDING"):
            bundle.load(folder, bad, day)
    with monkeypatch.context() as m:  # another version of the library that cuts the letters differently
        original = text.vectors
        m.setattr(text, "vectors", lambda t: original(t)[:, ::-1])
        with pytest.raises(ValueError, match="TEXT_STAGE_PROBE"):
            bundle.load(folder, active, DEC)
    for name in (*bundle.FILES, "manifest.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / bundle.WEIGHTS_FILE).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="TEXT_STAGE_BINDING"):
        bundle.load(tmp_path, active, DEC)


def test_pins_cover_every_file_the_serving_path_loads_from_the_new_package():
    assert {f"scripts/stable_text_stage/{n}.py" for n in ("__init__", "text", "formula", "bundle")} <= set(bundle.CODE)
    assert set(release.PINS) == {str(c.ROOT / p) for p in bundle.CODE}
