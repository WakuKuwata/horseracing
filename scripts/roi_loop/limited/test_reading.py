"""reading.py(過去走 8 走を 1 走ずつ読む点数)の単体テスト。

  training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_reading.py -q
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reading as RD
import years as Y

DAY = dt.date(2027, 1, 24)
R0, R1, R2, R3 = "202606010101", "202706010101", "202706010601", "202706010801"
C, M = len(RD.V.NEAR), len(RD.V.ITEMS)


def run(race, horse, day, idm=0.0, **k):
    return {**dict.fromkeys(RD.R_COLS, 0.0), "race_id": race, "horse_id": horse, "day": pd.Timestamp(day), "distance": 1600.0, "track_code": 1.0, "jockey": "J1", "n": 2.0, "idm": idm, **k}


def flow(race, horse, day):
    return {**dict.fromkeys(RD.FL.RAW_COLS, 1.0), "race_id": race, "horse_id": horse, "race_date": pd.Timestamp(day), "venue": "06"}


def tree(path):
    g = np.random.default_rng(1)
    x = g.normal(size=(400, M + C + len(RD.V.TODAY)))
    m = lgb.train({"num_leaves": 4, "min_data_in_leaf": 20, "verbosity": -1, "num_threads": 1}, lgb.Dataset(x, x[:, 0]), 12)
    m.save_model(str(path))
    return lgb.Booster(model_file=str(path))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """馬 a: 前年の 12/20 と、年内の 1/5・1/17(ちょうど 7 日前)に出走。馬 b: 初出走。z は a と一緒に走った馬。"""
    b = Y.staged(2027, tmp_path)
    b.table.mkdir(parents=True)
    p = RD.paths(b)
    p["tree"].parent.mkdir(parents=True)
    t = tree(p["tree"])
    pd.DataFrame([run(R0, "a", "2026-12-20", 1.0), run(R0, "z", "2026-12-20")]).to_parquet(p["runs"], index=False)
    pd.DataFrame([flow(R0, "a", "2026-12-20"), flow(R0, "z", "2026-12-20")]).to_parquet(RD.FL.path(b), index=False)
    w = np.zeros(RD.HEADS * (C + 1 + M))
    w[RD.HEADS * (C + 1)] = 0.2  # 1 つ目の重みの IDM だけを読む
    scale = {"items": RD.V.ITEMS, "mean": [0.0] * M, "std": [1.0] * M}
    p["scale"].write_text(json.dumps(scale))
    p["formula"].write_text(json.dumps({"b": 0.5, "trees": 10, "w": w.tolist(), "scale": scale, "fit_years": "2003〜2026", "probe": RD.score(RD.probe(), w, t, 10).tolist()}))
    days = {dt.date(2027, 1, 5): [run(R1, "a", "2027-01-05", 2.0), run(R1, "z", "2027-01-05")], dt.date(2027, 1, 17): [run(R2, "a", "2027-01-17", 3.0), run(R2, "z", "2027-01-17")]}
    monkeypatch.setattr(RD.FL, "files", lambda s, e: [(d, Path(str(d))) for d in days if s <= d <= e])
    monkeypatch.setattr(RD.FL, "day_rows", lambda d, _p: pd.DataFrame([flow(x["race_id"], x["horse_id"], d) for x in days[d]]))
    monkeypatch.setattr(RD, "_one", lambda d, _p: pd.DataFrame(days[d]))
    monkeypatch.setattr(RD.EN, "kyi_body", lambda d: b"x")
    monkeypatch.setattr(RD, "cards", lambda d, body: pd.DataFrame({"race_id": R3, "horse_id": ["a", "b", "gone"], "horse_number": [1.0, 2.0, 3.0], "jockey": "J1", "card": [50.0, 40.0, 30.0]}))
    feats = pd.DataFrame({"race_id": R3, "horse_id": ["b", "a"], "distance": 1600, "track_type": "芝"}, index=[7, 3])
    return b, RD.seal(b), feats, days, p


def test_reads_the_sealed_runs_and_the_runs_of_this_year(world, monkeypatch):
    b, want, feats, _, _ = world
    seen = {}
    real = RD.score
    monkeypatch.setattr(RD, "score", lambda v, *a: seen.update(v=v) or real(v, *a))
    x, info = RD.attach(feats, DAY, b, want)
    v, near, today, there = seen["v"]
    idm = RD.V.ITEMS.index("idm")
    assert v[0, :3, idm].tolist() == [3.0, 2.0, 1.0] and there.sum(1).tolist() == [3, 0, 0]  # 新しい順・1/17 はちょうど 7 日前
    assert (today[0, 0, RD.V.TODAY.index("today_size")], near[0, 0, RD.V.NEAR.index("order")]) == (3, 0)
    assert x.index.tolist() == [7, 3] and x[RD.ADJ].iloc[0] == 0.0 and x[RD.ADJ].iloc[1] != 0.0
    assert info["sed_days"] == 2 and info["horses_without_runs"] == 2


def test_runs_within_a_week_are_not_read(world, monkeypatch):
    b, want, feats, days, _ = world
    a = RD.attach(feats, dt.date(2027, 1, 23), b, want)
    days[dt.date(2027, 1, 17)] = [run(R2, "a", "2027-01-17", 99.0)]
    assert a[1]["sed_days"] == 1 and a[0].equals(RD.attach(feats, dt.date(2027, 1, 23), b, want)[0])


def test_the_score_is_the_shared_average_of_the_runs():
    """重み 0・κ 0 なら、1 つの項目の点数は 合計 ÷(わかっている走の数 + 1)。"""
    w = np.zeros(RD.HEADS * (C + 1 + M))
    w[RD.HEADS * (C + 1)] = 1.0
    v = np.full((2, 8, M), np.nan, "float32")
    v[0, :3, 0] = [1, 2, np.nan]
    there = np.arange(8) < np.array([[3], [0]])

    class Nothing:
        def predict(self, x, **_):
            return np.ones(len(x))

    got = RD.score((v, np.zeros((2, 8, C), "float32"), np.zeros((2, 8, 5), "float32"), there), w, Nothing(), 1)
    assert np.allclose(got, [3 / 3 + 3 / 4, 0])  # 木の分は 1 × 走の重みの合計 3 / (3 + 1)


def test_the_score_of_a_horse_does_not_depend_on_the_others(tmp_path):
    v, near, today, there = RD.probe()
    w = np.random.default_rng(2).normal(size=RD.HEADS * (C + 1 + M)) * 0.1
    t = tree(tmp_path / "t.txt")
    a = RD.score((v, near, today, there), w, t, 10)
    b = np.concatenate([RD.score((v[i:i + 1], near[i:i + 1], today[i:i + 1], there[i:i + 1]), w, t, 10) for i in range(len(v))])
    assert np.allclose(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", ["runs", "tree"])
def test_changed_files_stop(world, name):
    b, want, feats, _, p = world
    p[name].write_bytes(p[name].read_bytes() + b"x")
    with pytest.raises(ValueError, match="READING_FILES_CHANGED"):
        RD.attach(feats, DAY, b, want)


def test_a_formula_that_scores_differently_stops(world):
    b, want, feats, _, _ = world
    with pytest.raises(ValueError, match="READING_PROBE_CHANGED"):
        RD.attach(feats, DAY, b, {**want, "trees": 5})


def test_a_horse_missing_from_todays_entry_stops(world):
    b, want, feats, _, _ = world
    with pytest.raises(ValueError, match="READING_ADJ_NOT_FINITE"):
        RD.attach(feats.assign(horse_id=["b", "nobody"]), DAY, b, want)


def test_a_day_without_its_entry_stops(monkeypatch, tmp_path):
    monkeypatch.setattr(RD.EN, "kyi_body", lambda d: None)
    with pytest.raises(ValueError, match="KYI_MISSING:2027-01-05"):
        RD._one(dt.date(2027, 1, 5), tmp_path / "x")


def test_a_scale_that_differs_from_the_research_is_not_sealed(world):
    b, _, _, _, p = world
    p["scale"].write_text(json.dumps({**json.loads(p["scale"].read_text()), "mean": [1.0] * M}))
    with pytest.raises(ValueError, match="READING_SCALE"):
        RD.seal(b)


def test_one_run_row(monkeypatch):
    """SED の位置と、レースの中だけで決まる値。"""
    def rec(n, finish, clock, last3f, odds, pop, weight, diff, abnormal=0, corner=1):
        d = bytearray(b" " * 374)
        for at, s in ((9, f"{n:02d}"), (19, "20270105"), (63, "1600"), (67, "1"), (141, f"{finish:02d}"), (143, str(abnormal)), (144, clock), (175, f"{odds:6.1f}"), (181, f"{pop:02d}"),
                      (183, " 50"), (262, last3f), (309, " 0"), (311, f"{corner:2d}"), (315, f"{corner:2d}"), (323, "10001"), (333, weight), (336, diff), (195, "010")):
            d[at - 1:at - 1 + len(s)] = s.encode()
        return bytes(d)

    recs = [rec(1, 1, "1335", "340", 2.0, 2, "480", "+ 4"), rec(2, 2, "1345", "350", 4.0, 1, "  0", "  0", corner=2), rec(3, 0, "    ", "   ", 8.0, 3, "470", "- 2", abnormal=1)]
    monkeypatch.setattr(RD.MR, "_records", lambda *a: recs)
    monkeypatch.setattr(RD.P, "race_and_horse", lambda d, day: (R1, f"h{int(d[8:10])}"))
    monkeypatch.setattr(RD, "cards", lambda d, b: pd.DataFrame({"race_id": R1, "horse_id": ["h1", "h2", "h3"], "card": [50.0, 40.0, 0.0]}))
    r = RD.run_rows(dt.date(2027, 1, 5), b"", b"").set_index("horse_id")
    a, z = r.loc["h1"], r.loc["h2"]
    assert len(r) == 2 and (a.n, a.strength, a.finish, z.finish) == (2, 45, 0.5, -0.5) and (a.jockey, a.trouble, a.idm) == ("10001", 1, 50)
    assert np.allclose([a.time_gap, z.time_gap, a.last3f, a.popularity], [0, -0.625, 0.5, np.log(2) / 2]) and (a.beat, z.beat) == (1, -1)
    assert (a.early, z.early, a.gain) == (0.5, -0.5, 0) and (a.bw_diff, a.bw_field) == (4, 0) and np.isnan(z.bw_diff) and np.isnan(z.bw_field)


def test_only_from_2026_and_nothing_is_added_without_the_seal():
    assert not RD.on(Y.staged(2025)) and RD.on(Y.staged(2026)) and RD.on(Y.staged(2027))
    assert RD.add(pd.DataFrame({"x": [1]}), {}) == 0.0 and RD.add(pd.DataFrame({RD.ADJ: [0.5]}), {"reading": {}}).tolist() == [0.5]
