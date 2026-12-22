"""Dirt exact-place marginals and blend invariants on synthetic fields."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from scripts.dirt_exact import model


def test_marginals_match_ordered_finish_enumeration():
    win = np.arange(1, 9) / 36
    b = np.arange(2, 10)[::-1]
    d = np.array([2, 7, 6, 5, 9, 10, 2, 8])
    expected = np.column_stack([win, win])
    for i, j, k in permutations(range(8), 3):
        p = win[i] * b[j] / (b.sum() - b[i]) * d[k] / (d.sum() - d[i] - d[j])
        expected[j] += p
        expected[k, 1] += p
    actual = model._marginal(win, np.log(np.column_stack([b, d])))
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def test_allocate_each_finish_slot_respects_capacity():
    cap = np.linspace(0.1, 0.6, 20)
    first = np.array([0, 8])
    group = np.repeat([0, 1], [8, 12])
    out = model._allocate(np.linspace(-6, 6, len(group)), cap, first, group)
    assert ((0 < out) & (out < cap)).all()
    np.testing.assert_allclose(np.add.reduceat(out, first), 1, atol=1e-14, rtol=0)


def test_exact_blend_with_neutral_coefficients(monkeypatch):
    rows = pd.concat(
        [
            pd.DataFrame(
                dict(
                    race_id=name,
                    track_code=track,
                    field_size=size,
                    horse_id=np.arange(size),
                    horse_number=np.arange(size) + 1,
                )
            )
            for name, track, size in [
                ("dirt", 2, 8),
                ("small", 2, 7),
                ("jump", 3, 8),
                ("turf", 1, 8),
                ("dirt2", 2, 10),
            ]
        ],
        ignore_index=True,
    )
    rows = rows.assign(**dict.fromkeys(set(model.EXTRA) - {"field_size"}, np.nan))
    n = len(model.FEATURES)
    neutral = dict(
        features=model.FEATURES,
        mean=[0.0] * n,
        scale=[1.0] * n,
        weights=[0.0] * (n + 1),
    )
    fit = dict(
        recipe="direct_fixed_10",
        weight=[0.3, 0.3, 0.1],
        root={},
        model={"2": neutral, "3": neutral},
    )
    baseline = np.arange(1, 4) / rows.field_size.to_numpy()[:, None]

    def stages(card, root):
        assert set(card.race_id) == {"dirt", "dirt2"}
        bias = card.horse_number.to_numpy() * 0.15
        return np.column_stack([bias, -bias])

    monkeypatch.setattr(model, "_stages", stages)
    actual = model.correct(rows, baseline, baseline, fit)
    np.testing.assert_array_equal(actual[:, 0], baseline[:, 0])
    for name, group in rows.groupby("race_id"):
        idx = group.index
        if name in {"dirt", "dirt2"}:
            bias = group.horse_number.to_numpy() * 0.15
            raw = model._marginal(baseline[idx, 0], np.column_stack([bias, -bias]))
            expected = 0.9 * baseline[idx, 1:] + 0.1 * raw
            np.testing.assert_allclose(actual[idx, 1:], expected, atol=1e-14, rtol=0)
        else:
            np.testing.assert_array_equal(actual[idx], baseline[idx])

    for col, error in [
        ("horse_id", "ROSTER"),
        ("horse_number", "ROSTER"),
        ("field_size", "FIELD"),
    ]:
        bad = rows.copy()
        bad.loc[0, col] = 1 if col == "horse_id" else 2
        with pytest.raises(ValueError, match="DIRT_EXACT_" + error):
            model.correct(bad, baseline, baseline, fit)


def test_features_reject_history_inside_seven_day_lag(tmp_path):
    from datetime import date, datetime, timezone
    from types import SimpleNamespace
    from scripts.dirt_exact import features

    day = date(2026, 12, 20)
    rows = pd.DataFrame(
        dict(
            race_id="A",
            race_date=str(day),
            track_code=2,
            field_size=8,
            horse_id=np.arange(8),
            horse_number=np.arange(8) + 1,
        )
    )
    with pytest.raises(ValueError, match="DIRT_EXACT_DATED_CARD"):
        features.build(
            rows,
            day,
            datetime(2026, 12, 20, 0, tzinfo=timezone.utc),
            pd.DataFrame(dict(race_date=["2026-12-13", "2026-12-14"])),
            [],
            root=tmp_path,
            ukc_member=None,
            bac_member=SimpleNamespace(kind="BAC", day=day),
            form_archive_sha="a" * 64,
        )
