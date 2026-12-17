import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r7  # noqa: E402


def _o() -> pd.DataFrame:
    return pd.DataFrame({"race_id": ["a"] * 3 + ["b"] * 3, "horse_number": [1, 2, 3] * 2, "Ow": [2.0, 2.0, 25.0, 3.0, 5.0, 19.0],
                         "M1_p_win": [0.5, 0.65, 0.5, 0.2, 0.19, 0.04], "M1_r_win": 1.0, "M00_p_win": [0.4, 0.4, 0.04, 0.3, 0.15, 0.04], "M00_r_win": 1.0})


def test_masks():
    m = {k: np.flatnonzero(v).tolist() for k, v in r7.masks(_o()).items()}
    # 1 レース目: 期待払戻 1.0・1.3・12.5(20 倍超)→ 2 番。2 レース目: 0.6・0.95・0.76 → 案は買わず、今の買い方は 2 番
    assert m == {"plan": [1], "C1": [0, 1, 3, 4, 5], "C2": [0], "C3": [], "current": [1, 4]}


def test_masks_refuse_unsorted_rows():
    with pytest.raises(SystemExit, match="ROWS_NOT_SORTED"):
        r7.masks(_o().iloc[::-1].reset_index(drop=True))


def _b(lower=1.01, ctrl=0.01, cur=0.01, c2=0.1, c3=-np.inf):
    return {"lower": lower, "diff": {"C1": {"lower": ctrl}, "C2": {"lower": c2}, "C3": {"lower": c3}, "current": {"lower": cur}}}


YEARS = dict(zip(range(2019, 2027), [1.1, 1.1, 1.1, 1.1, 1.1, 0.9, None, 0.9]))


@pytest.mark.parametrize("kw,want", [
    ({}, "ADOPT"), ({"b": _b(lower=1.0)}, "REFERENCE_BUY"), ({"b": _b(lower=0.8999)}, "NONE"), ({"b": _b(ctrl=0.0)}, "NONE"), ({"b": _b(cur=0.0)}, "NONE"),
    ({"by_year": YEARS | {2019: 1.0}}, "REFERENCE_BUY"), ({"last3": 1.0}, "REFERENCE_BUY"), ({"top10_zero": 1.0}, "REFERENCE_BUY"), ({"bets": 299}, "NONE"), ({"hits": 29}, "NONE"),
    ({"c3_bets": 5}, "NONE"), ({"c3_bets": 5, "b": _b(c3=0.1)}, "ADOPT"), ({"b": _b(c2=-np.inf)}, "NONE")])
def test_verdict(kw, want):
    assert r7.verdict(**({"b": _b(), "bets": 300, "hits": 30, "by_year": YEARS, "last3": 1.01, "top10_zero": 1.01, "c3_bets": 0} | kw))["verdict"] == want


def test_bounds_are_close_to_the_normal_ones_and_wider_for_alpha():
    rng = np.random.default_rng(1)
    cost = {"plan": np.full(800, 300.0), "C1": np.full(800, 1000.0), "current": np.full(800, 500.0)}
    paid = {k: v * rng.gamma(4, 0.25, 800) * f for (k, v), f in zip(cost.items(), (1.2, 0.8, 0.95))}
    b = r7.bounds(cost, paid, boot=40000, seed=3)
    roi, lb95 = r7.D.lower(cost["plan"], paid["plan"])
    assert b["roi"] == pytest.approx(roi) and b["lower"] == pytest.approx(roi - (roi - lb95) / 1.645 * 3.12, abs=0.01)
    assert b["diff"]["C1"]["diff"] - b["diff"]["C1"]["lower"] > 1.5 * (b["diff"]["current"]["diff"] - b["diff"]["current"]["lower"])


def test_years_are_fixed_to_eight():
    with pytest.raises(SystemExit, match="YEARS_NOT_FIXED"):
        r7.verdict(_b(), 300, 30, {y: 1.1 for y in range(2019, 2024)}, 1.1, 1.1, 0)


def test_bounds_finish_when_a_series_cannot_be_resampled():
    cost = {"plan": np.full(200, 100.0), "C1": np.full(200, 100.0), "C2": np.r_[100.0, np.zeros(199)], "C3": np.zeros(200), "current": np.full(200, 100.0)}
    paid = {k: v * np.random.default_rng(1).gamma(4, 0.25, 200) for k, v in cost.items()}
    b = r7.bounds(cost, paid, boot=4000, seed=1)
    assert np.isfinite(b["lower"]) and np.isfinite(b["diff"]["C1"]["lower"])
    assert b["diff"]["C2"]["lower"] == b["diff"]["C3"]["lower"] == -np.inf
    none = r7.bounds(cost | {"plan": np.zeros(200)}, paid | {"plan": np.zeros(200)}, boot=100)
    assert none["lower"] == -np.inf


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(r7, "ROOT", tmp_path)
    monkeypatch.setattr(r7, "OUT", tmp_path)
    for n in ("PREREG", "SEAL", "RESULT"):
        monkeypatch.setattr(r7, n, tmp_path / n)
    monkeypatch.setattr(r7, "STARTS", tmp_path / "started")
    monkeypatch.setattr(r7, "CODE", ["c.py"])
    monkeypatch.setattr(r7, "DATA", ["panel", "pred", "pre.json"])
    for n in ("c.py", "panel", "pred"):
        (tmp_path / n).write_text(n)
    h = {n: r7.sha(tmp_path / n) for n in ("c.py", "panel", "pred")}
    (tmp_path / "pre.json").write_text(json.dumps({"ok": True, "pred_sha256": h["pred"]}))
    r7.PREREG.write_text(json.dumps({"code_sha256": {"c.py": h["c.py"]}}))
    r7.SEAL.write_text(json.dumps({"prereg_sha256": r7.sha(r7.PREREG), "data_sha256": {"panel": h["panel"], "pred": h["pred"], "pre.json": r7.sha(tmp_path / "pre.json")}}))
    log = [{"kind": "past_cycle_r7_prereg", "prereg_sha256": r7.sha(r7.PREREG)}, {"kind": "past_cycle_r7_seal", "seal_sha256": r7.sha(r7.SEAL)}]
    monkeypatch.setattr(r7, "ledger", lambda: log)
    return tmp_path, log


def test_registration_must_come_first_and_files_must_match(files):
    d, log = files
    assert r7.registered()["seal"] == r7.sha(r7.SEAL)
    log.reverse()
    with pytest.raises(SystemExit, match="NOT_REGISTERED"):
        r7.registered()
    log.reverse()
    (d / "pred").write_text("changed")
    with pytest.raises(SystemExit, match="CHANGED:pred"):
        r7.registered()


def test_score_starts_once_and_resumes_only_with_a_ledger_line(files):
    d, log = files
    g = r7.registered()
    r7.begin(g)
    with pytest.raises(SystemExit, match="ALREADY_SCORED"):
        r7.begin(g)
    log.append({"kind": "past_cycle_r7_resume", "seal_sha256": g["seal"]})
    r7.begin(g)
    assert len(r7.starts()) == 2
    log.append({"kind": "past_cycle_r7_resume", "seal_sha256": g["seal"]})
    r7.RESULT.write_text("{}")
    with pytest.raises(SystemExit, match="ALREADY_SCORED"):
        r7.begin(g)
