"""220: CHA / KAB / KKA feature rules, arm names and the winner loss."""

import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_untested220 import features as Fe
from scripts.jrdb_untested220 import fit as Fi
from scripts.jrdb_untested220 import raw as R

HERE = Path(__file__).resolve().parents[1] / "jrdb_untested220"


def test_blank_is_zero_only_for_count_fields():
    text = pd.Series(["  3", "   ", "-12", "abc"])
    assert Fe.number(text, blank_is_zero=True).tolist()[:3] == [3.0, 0.0, -12.0]
    out = Fe.number(text, blank_is_zero=False)
    assert out.iloc[0] == 3.0 and np.isnan(out.iloc[1]) and np.isnan(out.iloc[3])


def _base():
    return pd.DataFrame(
        {
            "race_id": ["201306040501", "201306040501", "202401010101"],
            "horse_id": ["h1", "h2", "h3"],
            "horse_number": [1, 2, 1],
            "race_date": ["2013-09-17", "2013-09-17", "2024-01-06"],
            "track_type": ["芝", "芝", "ダ"],
            "race_day": [dt.date(2013, 9, 17), dt.date(2013, 9, 17), dt.date(2024, 1, 6)],
        }
    )


def test_postponed_race_takes_the_latest_file_not_after_the_race(tmp_path, monkeypatch):
    rows = []
    for day, value in ((dt.date(2013, 9, 16), "100"), (dt.date(2013, 9, 17), "200"), (dt.date(2013, 9, 18), "999")):
        for number in ("01", "02"):
            rows.append({"key": "06134501", "horse_number": number, "file_day": day, "member": f"x{day}", "v": value})
    (tmp_path / "raw").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "raw/CHA.parquet")
    monkeypatch.setattr(R, "ART", tmp_path)
    merged = Fe.per_horse("CHA", _base())
    assert merged.v.tolist()[:2] == ["200", "200"]  # 09-17 file; the 09-18 file is after the race
    assert merged.v.isna().tolist()[2]  # no source row stays missing, the row is kept
    assert merged[Fe.KEYS].equals(_base()[Fe.KEYS])


def test_kab_matches_meeting_day_and_surface_and_drops_other_editions(tmp_path, monkeypatch):
    def row(kubun, turf_state, dirt_state, date="20240106"):
        return {
            "kaisai_key": "012411", "date": date, "data_kubun": kubun, "file_day": dt.date(2024, 1, 6),
            "weather": "1", "turf_state": turf_state, "dirt_state": dirt_state,
            **{f"turf_{p}": "1" for p in ("in", "mid", "out")}, **{f"dirt_{p}": "2" for p in ("in", "mid", "out")},
            "turf_baba_sa": "-10", "dirt_baba_sa": "-4 ",
            **{f"straight_{p}": "1 " for p in ("innermost", "inner", "mid", "outer", "outermost")},
            "consecutive_day": "3 ", "turf_kind": "1", "grass_cm": "    ", "rolled": "0", "antifreeze": "0",
            "rain_mm": "     ",
        }

    (tmp_path / "raw").mkdir()
    pd.DataFrame([row("4", "1 ", "3 "), row("1", "4 ", "4 ")]).to_parquet(tmp_path / "raw/KAB.parquet")
    monkeypatch.setattr(R, "ART", tmp_path)
    base = _base()
    base.loc[2, "race_id"] = "202401010105"  # 2024, venue 01, 1st meeting, day 1, race 5
    out, audit = Fe.build_kab(base)
    assert audit["rows_with_record"] == 1
    third = out.iloc[2]
    assert third[Fe.PREFIX + "kab_state"] == 3.0  # dirt race reads the dirt state of the 前日 edition
    assert third[Fe.PREFIX + "kab_baba_sa"] == -4.0
    assert np.isnan(third[Fe.PREFIX + "kab_grass_cm"])  # turf-only field on dirt
    assert third[Fe.PREFIX + "kab_rain_mm"] == 0.0  # blank Z field = 0 where the day has a row
    assert out.iloc[:2][list(Fe.GROUPS["B"])].isna().all().all()  # no row that day: all NaN


def test_kka_rates_are_missing_without_starts():
    base = _base().iloc[[2]].reset_index(drop=True)
    kka = pd.DataFrame({"file_day": [dt.date(2024, 1, 6)], **{
        f"{b}_{p}": ["  0"] for b in Fe.SELF_BLOCKS + Fe.PAIR_BLOCKS for p in ("1", "2", "3", "out")
    }, **{n: ["   "] for n in Fe.SIRE}})
    kka["jra_1"], kka["jra_out"] = "  1", "  3"
    import scripts.jrdb_untested220.features as module

    original = module.per_horse
    module.per_horse = lambda kind, b: kka
    try:
        e, e3, _ = Fe.build_kka(base)
    finally:
        module.per_horse = original
    assert e[Fe.PREFIX + "kka_jra_starts"].iloc[0] == 4.0
    assert e[Fe.PREFIX + "kka_jra_win_rate"].iloc[0] == 0.25
    assert np.isnan(e[Fe.PREFIX + "kka_turn_win_rate"].iloc[0])
    assert e3[Fe.PREFIX + "kka_sire_turf_rentai"].iloc[0] == 0.0


@pytest.mark.parametrize("arm", ["C3+X", "C3+B+H", "C3+H+H", "SK+H"])
def test_place_arm_names_are_closed(arm):
    with pytest.raises(ValueError):
        Fi.split("place", arm)


def test_arm_groups_in_registry_order():
    assert Fi.split("place", "C3+H+B+E") == ["H", "B", "E"]
    assert Fi.split("win", "SK") == []


def test_protocol_hash_is_recorded():
    raw = (HERE / "protocol.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (HERE / "protocol.hash.txt").read_text().strip()


def test_winner_loss_counts_races_not_horses():
    from scripts.jrdb_untested220 import evaluate as E

    frame = pd.DataFrame({"p": [0.5, 0.3, 0.2, 0.9, 0.1], "y": [1.0, 0, 0, 0, 1.0]})
    num, den = E.loss("win", frame)
    assert den.sum() == 2
    assert np.isclose(num.sum() / den.sum(), (-np.log(0.5) - np.log(0.1)) / 2)
    num2, den2 = E.loss("top2", frame)
    assert den2.sum() == 5
