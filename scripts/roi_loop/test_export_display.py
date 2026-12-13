"""export_display の抽出条件(training/.venv/bin/python -m pytest -q scripts/roi_loop/test_export_display.py)。"""

import json

import export_display as e


def row(name, rnd, timing, roi, control=False, basis="timed", fails=("p>=0.0025",), verdict="REJECT"):
    v = {"roi": roi, "ci_lo": roi - .3, "ci_hi": roi + .3, "n_races": 1000, "n_bets": 1200, "n_hits": 50,
         "hit_rate": .04, "roi_ex_top10": .7, "p_one_sided": .2}
    r = {"round": rnd, "name": name, "hypothesis": name, "angle": "a", "bet_type": "win", "price_basis": basis,
         "control": control, "D": {"roi": 1.1}, "V": v, "V_years": [1, 1, 1], "verdict": verdict, "fails": list(fails)}
    if timing:
        r["timing"] = timing
    return r


def run(tmp_path, monkeypatch, rows):
    led = tmp_path / "ledger.jsonl"
    led.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(e, "LEDGER", led)
    monkeypatch.setattr(e, "OUT", tmp_path / "display.json")
    e.main()
    return json.loads((tmp_path / "display.json").read_text())


def test_filters_latest_purchasable_non_control(tmp_path, monkeypatch):
    rows = [
        row("C01_win_fav", 1, None, .79, control=True, basis="close", fails=()),
        row("T_A01_x@t10", 4, "t10", 1.01),          # 旧ラウンド 101%
        row("R5_A01_x@t10", 5, "t10", .99),          # 新ラウンド 99% → 載らない
        row("R5_B01_x@final", 5, "final", 1.5),      # 確定で選んだ行 → 載らない
        row("R5_C01_x@tyb", 5, "tyb", 1.2, control=True),  # 対照 → 載らない
        row("R5_D01_x@tyb", 5, "tyb", 1.0),          # ちょうど 100% → 載る
        row("P02_x", 3, None, 1.1, basis="pre"),     # ラウンド 1〜3 の前日 → prev
        row("E01_x", 1, None, 1.3, basis="close"),   # 確定 → 載らない
    ]
    out = run(tmp_path, monkeypatch, rows)
    assert [(i["code"], i["timing"]) for i in out["items"]] == [("P02", "prev"), ("D01", "tyb")]
    assert out["tried"] == 3 and out["adopted"] == 0 and out["items"][0]["reasons"] == ["chance_not_excluded"]


def test_unknown_fail_reason_stops_export(tmp_path, monkeypatch):
    import pytest
    with pytest.raises(ValueError):
        run(tmp_path, monkeypatch, [row("C01_win_fav", 1, None, .79, control=True, basis="close", fails=()),
                                    row("R5_A01_x@tyb", 5, "tyb", 1.2, fails=("mystery",))])
