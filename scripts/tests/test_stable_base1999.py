import datetime as dt

import pytest

from scripts.jrdb_archive200 import long_dataset, morning_dataset
from scripts.jrdb_archive200 import odds_ablation as odds
from scripts.jrdb_loop_probe197 import common as P
from scripts.stable_base1999 import build, materials
from scripts.stable_base2007.build import BuildError


def test_first_year_remaps_only_the_fixed_2007_start_and_is_undone():
    seen = []
    original = long_dataset._inventory
    try:
        long_dataset._inventory = lambda root, begin, end: seen.append((begin, end)) or ({}, {})
        with build.first_year(1999):
            assert odds.TRAIN_START == 1999
            long_dataset._inventory(None, dt.date(2007, 1, 1), dt.date(2026, 11, 8))
            long_dataset._inventory(None, dt.date(2016, 1, 1), dt.date(2026, 11, 8))
        assert odds.TRAIN_START == 2016
    finally:
        long_dataset._inventory = original
    assert seen == [(dt.date(1999, 1, 1), dt.date(2026, 11, 8)), (dt.date(2016, 1, 1), dt.date(2026, 11, 8))]


def test_long_stage_lifts_only_the_2007_lower_bound(monkeypatch, tmp_path):
    codes = []

    def export(root, start, end, output):
        long_dataset.morning.require(False and start, "INVALID_HISTORICAL_DATES")
        codes.append("lifted")
        with pytest.raises(ValueError, match="OTHER"):
            long_dataset.morning.require(False, "OTHER")
        return output

    monkeypatch.setattr(long_dataset, "export", export)
    original = morning_dataset.require
    build.stage_long(1999, tmp_path)
    assert codes == ["lifted"] and morning_dataset.require is original
    with pytest.raises(ValueError, match="INVALID_HISTORICAL_DATES"):
        build.stage_long(1998, tmp_path)


def test_materials_window_wrapper_reads_the_window_at_call_time():
    original, raw_days = materials._window(dt.date(1999, 1, 1))
    seen = []
    saved = P.WINDOW
    try:
        P.WINDOW = (dt.date(1999, 1, 1), dt.date(2026, 11, 1))
        P_raw = P.raw_days
        P.raw_days = lambda kind, begin, end: seen.append((kind, begin, end)) or iter(())
        _, wrapped = materials._window(dt.date(1999, 1, 1))
        list(wrapped("KYI"))
        list(wrapped("SED", end=dt.date(2026, 10, 25)))
    finally:
        P.raw_days, P.WINDOW = P_raw, saved
    assert seen == [("KYI", dt.date(1999, 1, 1), dt.date(2026, 11, 1)),
                    ("SED", dt.date(1999, 1, 1), dt.date(2026, 10, 25))]
    assert original is P.raw_days


def test_confirm_draft_freeze_and_check(monkeypatch, tmp_path):
    from scripts import validation_ledger as vl
    from scripts.stable_base1999 import confirm
    from scripts.stable_base1999 import develop_history as dh
    from scripts.stable_base2007 import develop

    ledger = tmp_path / "ledger.json"
    state = vl.read()
    vl.write(state, ledger)
    monkeypatch.setattr(develop, "_load", lambda path: (None, {"receipt_sha": "rows-sha"}))
    monkeypatch.setattr(dh, "_materials", lambda: ({}, "materials-sha"))
    out = tmp_path / "protocol.json"
    protocol = confirm.draft("trees240", out, ledger=ledger)
    assert protocol["anchors"] == [f"{y}-{m}-01" for y in range(2007, 2011) for m in ("01", "07")]
    assert protocol["history_from"] == "1999-01-01" and protocol["candidate"]["variant"] == "trees240"
    with pytest.raises(BuildError, match="CONFIRM_PROTOCOL_NOT_FROZEN"):
        confirm.check(protocol)
    sha = confirm.freeze(out)
    import json
    frozen = json.loads(out.read_text())
    assert frozen["protocol_sha"] == sha
    confirm.check(frozen)
    with pytest.raises(BuildError, match="CONFIRM_HISTORY_TOO_SHORT"):
        confirm.draft("trees240", tmp_path / "p2.json", history_from="2006-01-01", ledger=ledger)
    with pytest.raises(BuildError, match="CONFIRM_UNKNOWN_VARIANT"):
        confirm.draft("control", tmp_path / "p3.json", ledger=ledger)
    monkeypatch.setattr(dh, "_materials", lambda: ({}, "other"))
    with pytest.raises(BuildError, match="CONFIRM_MATERIALS_CHANGED"):
        confirm.check(frozen)


def test_obstacle_first_year_swaps_start_long_and_clock_dataset_and_is_undone(tmp_path):
    from scripts.jrdb_archive200 import stable_obstacle_clock_study as clock
    from scripts.jrdb_archive200 import stable_obstacle_features as of
    from scripts.stable_base1999 import obstacle_rows

    before = (of.ARCHIVE_START, of.LONG, clock.ref.DATA)
    with obstacle_rows.first_year(1999, tmp_path):
        assert of.ARCHIVE_START == dt.date(1999, 1, 1)
        assert of.LONG == obstacle_rows.LONG[1999]
        assert clock.ref.DATA == tmp_path
    assert (of.ARCHIVE_START, of.LONG, clock.ref.DATA) == before
    with obstacle_rows.first_year(2007):
        assert (of.ARCHIVE_START, of.LONG, clock.ref.DATA) == before
