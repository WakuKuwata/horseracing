from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_obstacle_clock_release as release


def _two_fields():
    rows = pd.DataFrame({
        "race_date": ["2026-11-21"] * 8,
        "race_id": ["early"] * 4 + ["later"] * 4,
        "horse_id": [f"horse-{i}" for i in range(8)],
        "horse_number": [1, 2, 3, 4] * 2,
        "field_size": [4] * 8,
        "kyusha_index": [0., 1., -2., 3.] * 2,
        "chokyo_index": [3., -2., 1., 0.] * 2,
    })
    p = np.tile([[.4, .7, .87], [.3, .5, .75], [.2, .45, .73], [.1, .35, .65]], (2, 1))
    form = np.zeros((8, len(release.clock.HALF_LIVES), 8))
    coef = np.zeros((12, 4))
    coef[8, 0] = .5
    return rows, p, form, coef


def test_missing_indices_and_clock_use_exact_parent_per_race():
    rows, p, form, coef = _two_fields()
    expected, fallback = release.apply(rows, p, form, coef)
    assert not fallback
    assert not np.array_equal(expected, p)

    for key in release.KYI:
        broken = rows.copy()
        broken.loc[0, key] = np.nan
        values, fallback = release.apply(broken, p, form, coef)
        assert fallback == {"early": "OBSTACLE_CLOCK_KYI_UNAVAILABLE"}
        np.testing.assert_array_equal(values[:4], p[:4])
        np.testing.assert_array_equal(values[4:], expected[4:])

    form[4, release.RECIPE["clock_version"], 0] = np.nan
    values, fallback = release.apply(rows, p, form, coef)
    assert fallback == {"later": "OBSTACLE_CLOCK_HISTORY_UNAVAILABLE"}
    np.testing.assert_array_equal(values[:4], expected[:4])
    np.testing.assert_array_equal(values[4:], p[4:])


def test_parent_fallback_stays_exact_and_market_data_has_no_effect():
    rows, p, form, coef = _two_fields()
    blocked = {"early": "OBSTACLE_IDM_UNAVAILABLE"}
    expected, fallback = release.apply(rows, p, form, coef, parent_fallback=blocked)
    assert fallback == {"early": "OBSTACLE_CLOCK_PARENT_FALLBACK"}
    np.testing.assert_array_equal(expected[:4], p[:4])
    assert not np.array_equal(expected[4:], p[4:])

    columns = ("win_odds", "place_odds_low", "place_odds_high", "kijun_odds", "kijun_place_odds",
               "jockey_index", "sogo_index", "info_index")
    odds_changed = rows.assign(**{key: [777.0] * 8 for key in columns})
    values, fallback = release.apply(odds_changed, p, form, coef, parent_fallback=blocked)
    np.testing.assert_array_equal(values, expected)
    assert fallback == {"early": "OBSTACLE_CLOCK_PARENT_FALLBACK"}


def test_unbalanced_overlay_retains_exact_parent(monkeypatch):
    rows, p, form, coef = _two_fields()
    monkeypatch.setattr(release.v2, "_balanced", lambda base, shift: np.full_like(base, np.nan))

    values, fallback = release.apply(rows, p, form, coef)

    np.testing.assert_array_equal(values, p)
    assert fallback == {"early": "OBSTACLE_CLOCK_ADJUSTMENT_INVALID", "later": "OBSTACLE_CLOCK_ADJUSTMENT_INVALID"}


def test_clock_projection_requires_actual_cutoff_and_parent_receipts(monkeypatch, tmp_path):
    rows, _, _, _ = _two_fields()
    rows = rows.assign(venue_code="03", distance=2770)
    day = date(2026, 11, 21)
    cutoff = datetime.fromisoformat("2026-11-21T08:00:00+09:00")
    member = SimpleNamespace(day=date(2026, 11, 14))
    receipt = {"kind": "SED", "available_at": "2026-11-15T20:00:00+09:00"}
    finished = pd.DataFrame({"track_code": [3, 3, 1], "result_status": ["finished", "stopped", "finished"]})
    archive = release.clock.enrich([["2026-11-07", "old", "horse-0", 1, 2770, 3, 184., .8, 1., .2]])
    calls = []

    def members(root, upper, observed_cutoff):
        assert root == tmp_path.resolve()
        assert upper == date(2026, 11, 14)
        assert observed_cutoff == cutoff
        calls.append(observed_cutoff)
        return [member]

    def finishers(frame):
        assert frame.index.tolist() == [0]
        return "finished-keys"

    def decode(record, keys):
        assert record is member and keys == "finished-keys"
        return [["2026-11-14", "new", "horse-1", 1, 2770, 3, 182., .9, 1., .1]]

    monkeypatch.setattr(release.clock.src, "_recent_members", members)
    monkeypatch.setattr(release.clock.src.morning, "reference", lambda record: receipt)
    monkeypatch.setattr(release.clock.src, "sed_history", lambda record: finished)
    monkeypatch.setattr(release.clock.src, "_history_frame", lambda source: source)
    monkeypatch.setattr(release.clock, "keys", finishers)
    monkeypatch.setattr(release.clock, "decode_finishers", decode)

    form = release._production_form(tmp_path, rows, day, cutoff, archive, {"recent_formal_sed": [receipt]})
    assert calls == [cutoff]
    assert np.isfinite(form).all()
    assert np.count_nonzero(form[0]) > 0
    assert np.count_nonzero(form[1]) > 0
    assert np.count_nonzero(form[2:]) == 0
