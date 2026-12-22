from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1]/"roi_explore/highhit_20261107/metrics.py"
SPEC = importlib.util.spec_from_file_location("highhit_metrics", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def frame():
    rows = []
    for day in range(1, 5):
        for n in (6, 8):
            race = f"2021{day:06d}{n:02d}"
            p = np.array([.4, .3, .2]+[.1/(n-3)]*(n-3))
            p2 = p*2
            p3 = np.array([.9, .8, .7]+[.6/(n-3)]*(n-3))
            for number in range(1, n+1):
                y1, y2, y3 = int(number == 1), int(number <= 2), int(number <= 3)
                place = y2 if n <= 7 else y3
                rows.append({"race_id": race, "race_date": f"2021-01-{day:02d}",
                             "horse_id": str(number), "horse_number": number, "n": n,
                             "p_win": p[number-1], "p_top2": p2[number-1], "p_top3": p3[number-1],
                             "p_place": (p2 if n <= 7 else p3)[number-1],
                             "y_win": y1, "y_top2": y2, "y_top3": y3, "y_place": place,
                             "win_return_yen": 300*y1, "place_return_yen": 150*place,
                             "official_pair_eligible": True})
    return pd.DataFrame(rows)


def test_validation_and_place_rules():
    data = frame()
    m.validate(data)
    broken = data.copy()
    broken.loc[broken.n.eq(6), "p_place"] = broken.loc[broken.n.eq(6), "p_top3"]
    with pytest.raises(ValueError, match="Place must use"):
        m.validate(broken)


def test_selection_is_outcome_independent_and_threshold_inclusive():
    data = frame()
    before = m.select_bets(data)
    changed = data.copy()
    changed[["win_return_yen", "place_return_yen", "y_win", "y_place"]] = 0
    after = m.select_bets(changed)
    assert before[["policy", "race_id", "horse_id"]].equals(after[["policy", "race_id", "horse_id"]])
    assert before.loc[before.policy.eq("win_ge_030__win"), "horse_number"].eq(2).sum() == 8


def test_accounting_and_sequence():
    data = frame()
    bets = m.select_bets(data)
    selected = bets.loc[bets.policy.eq("win_ge_030__win")]
    result = m.account(selected, data)
    assert result["n"] == 16
    assert result["roi"] == 1.5
    assert result["hit_rate"] == .5
    assert result["max_loss_streak"] == 1
    assert result["max_drawdown_yen"] == 100
    assert result["top5_removed_profit_yen"] == -700
    assert result["race_coverage"] == 1
    assert result["day_coverage"] == 1


def test_calibration_metrics_and_empty_universe():
    data = frame()
    result = m.quality(data)
    p, y = data.p_win.to_numpy(), data.y_win.to_numpy()
    assert result["heads"]["win"]["brier"] == pytest.approx(((p-y)**2).mean())
    assert result["heads"]["win"]["ece_20_equal_width"] >= 0
    empty = data.iloc[:0]
    assert m.quality(empty)["heads"]["win"] is None
    assert m.account(m.select_bets(data).iloc[:0], empty)["roi"] is None


def test_ratio_undefined_and_exact_constant():
    missing = m.ratio_ci(np.array([1., 0.]), np.array([1., 0.]), .05)
    assert missing["ci"] is None and missing["undefined_replicates"] == 1
    assert m.ratio_ci(np.array([2., 4.]), np.array([1., 2.]), .05)["ci"] == [2., 2.]


def test_evaluate_all_cells_and_annual():
    report, bets, annual, bands, daily = m.evaluate(frame(), b=80)
    assert len(report["policies"]) == 12
    assert len(annual) == 12
    assert len(bands) == 15
    assert len(daily) == 48
    assert bets.groupby("policy").size().gt(0).all()
    row = next(x for x in report["policies"] if x["policy"] == "win_ge_030__win")
    assert row["intervals"]["roi"]["ci"] == [1.5, 1.5]
    assert report["can_adopt"] is False
    assert report["eligible_for_verdict"] is False


def test_fixed_cohort_is_not_filtered_by_official_pair_flag():
    data = frame()
    mask = data.race_date.eq("2021-01-01")
    data.loc[mask, "official_pair_eligible"] = False
    m.validate(data)
    report, bets, _, _, _ = m.evaluate(data, b=40)
    assert bets.race_date.eq("2021-01-01").any()
    assert report["calibration_cohort"]["races"] == 8
    assert report["calibration_official_pair_subset"]["races"] == 6
    data.loc[mask, "win_return_yen"] = np.nan
    with pytest.raises(ValueError, match="payouts"):
        m.validate(data)


def test_win_only_and_calibration_only_cohorts():
    data = frame()
    data.place_return_yen = np.nan
    report, bets, _, bands, _ = m.evaluate(data, b=40, tickets=("win",), cohort="win_proxy")
    assert len(report["policies"]) == 6
    assert sum(p["primary"] for p in report["policies"]) == 3
    assert bets.ticket.eq("win").all()
    assert all(row["roi"] is None for row in bands if row["head"] == "place")
    data.win_return_yen = np.nan
    report, bets, annual, _, _ = m.evaluate(data, b=40, tickets=(), cohort="calibration_all")
    assert not report["policies"] and bets.empty and not annual
    assert report["calibration_cohort"]["n"] == len(data)


def test_incomplete_field_rejected():
    data = frame().iloc[1:]
    with pytest.raises(ValueError, match="Incomplete race field"):
        m.validate(data)


def test_calibration_only_cli_preserves_empty_ledgers(tmp_path):
    data = frame()
    data[["win_return_yen", "place_return_yen"]] = np.nan
    prepared = tmp_path/"prepared.parquet"
    data.to_parquet(prepared, index=False)
    protocol = tmp_path/"protocol.json"
    protocol.write_text(json.dumps({"bootstrap": m.BOOTSTRAP,
                                    "inputs_and_source_sha256": {str(prepared): m.sha(prepared),
                                                                 str(PATH): m.sha(PATH)}}))
    output = tmp_path/"output"
    completed = subprocess.run([sys.executable, str(PATH), "--input", str(prepared),
                                "--out", str(output), "--protocol", str(protocol),
                                "--cohort", "calibration_all", "--calibration-only"],
                               capture_output=True, text=True, check=True)
    assert json.loads(completed.stdout)["policies"] == 0
    assert pd.read_parquet(output/"policy-bets.parquet").empty
    assert pd.read_parquet(output/"policy-days.parquet").empty
    assert json.loads((output/"result.json").read_text())["calibration_cohort"]["races"] == 8
