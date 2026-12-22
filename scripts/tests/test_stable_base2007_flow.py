import numpy as np
import pandas as pd

from scripts.stable_base2007 import flow_measure as F


def _runs(tmp_path, rows):
    f = pd.DataFrame(rows, columns=["race_id", "horse_id", "race_date", "gap4"])
    f["race_date"] = pd.to_datetime(f.race_date)
    for c in F.RUN[1:]:
        f[c] = 0.0
    f.to_parquet(tmp_path / "runs.parquet")


def test_last_run_and_mean_of_three_leave_out_the_last_seven_days(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "SOURCE", tmp_path)
    _runs(tmp_path, [("a", "h1", "2020-01-01", 9.0), ("b", "h1", "2020-02-01", 1.0), ("c", "h1", "2020-03-01", 2.0),
                     ("d", "h1", "2020-04-01", 6.0), ("e", "h1", "2020-04-20", 100.0), ("f", "h1", "2020-06-01", 100.0)])
    data = pd.DataFrame({"race_id": "x", "horse_id": ["h2", "h1"], "race_date": pd.Timestamp("2020-04-26")})
    out = F.extra(data, "flow")
    assert out.iloc[0].isna().all()
    assert out.iloc[1][["r_prev_gap4", "r_mean3_gap4"]].tolist() == [6.0, 3.0]


def test_shuffled_moves_whole_rows_inside_a_race(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "SOURCE", tmp_path)
    horses = [f"h{i}" for i in range(12)]
    _runs(tmp_path, [(f"r{i}", h, "2020-01-01", float(i)) for i, h in enumerate(horses)])
    data = pd.DataFrame({"race_id": ["x"] * 6 + ["y"] * 6, "horse_id": horses, "race_date": pd.Timestamp("2020-02-01")})
    own, mixed = (F.extra(data, a).r_prev_gap4.to_numpy() for a in ("flow", "shuffled"))
    assert not np.array_equal(own, mixed)
    for part in (slice(0, 6), slice(6, 12)):
        assert sorted(own[part]) == sorted(mixed[part])


def test_confirmation_verdict_needs_both_place_heads_and_no_harm():
    from scripts.stable_base2007.flow_confirm import verdict

    def part(**changed):
        names = ("winner_nll", "top2_bce", "top3_bce")
        return {m: dict(zip(("delta", "ci95"), changed.get(m, (-0.01, [-0.02, -0.001])), strict=True)) for m in names}

    wide = (-0.001, [-0.01, 0.01])
    assert verdict(part(winner_nll=wide), part(top2_bce=wide)) == "IMPROVES"
    assert verdict(part(top2_bce=wide), part()) == "NOT_CONFIRMED"
    assert verdict(part(winner_nll=(0.001, [-0.01, 0.01])), part()) == "NOT_CONFIRMED"
    assert verdict(part(), part(top3_bce=(0.001, [-0.01, 0.01]))) == "NOT_CONFIRMED"
