import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import second_stage_display as display

HEADS = display.HEADS


def _history(halves=("2025-01", "2025-07", "2026-01", "2026-07"), races=260, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for h, half in enumerate(halves):
        for r in range(races):
            x = rng.normal(size=8)
            base = rng.normal(size=8) * 0.3
            order = np.argsort(-(x + base + rng.gumbel(size=8)))
            p = np.exp(base) / np.exp(base).sum()
            for i in range(8):
                rows.append({"race_date": f"{half}-10", "race_id": f"{h}{r:04d}", "horse_id": f"{h}-{r}-{i}",
                             "horse_number": i + 1, "half": half, "x": x[i], "log_p": np.log(p[i]),
                             "win": int(order[0] == i), "top2": int(i in order[:2]), "top3": int(i in order[:3])})
    return pd.DataFrame(rows)


def test_stage_is_fitted_on_every_earlier_half_and_never_on_later_ones():
    data = _history()
    first = display.stage_add(data, ["x"], targets=("2026-01",))
    hit = data.half.eq("2026-01")
    assert first[hit].notna().all() and first[~hit].isna().all()
    assert np.corrcoef(first[hit], data.x[hit])[0, 1] > 0.5

    def flipped(half):
        other = data.copy()
        rows = other.half.eq(half)
        other.loc[rows, "win"] = other.loc[rows].groupby("race_id").win.transform(lambda s: s.to_numpy()[::-1])
        return display.stage_add(other, ["x"], targets=("2026-01",))[hit]

    assert np.array_equal(flipped("2026-07"), first[hit])        # a later half changes nothing
    assert np.array_equal(flipped("2026-01"), first[hit])        # nor does the scored half's own finish order
    assert not np.allclose(flipped("2025-01"), first[hit])       # the first earlier half is used
    assert not np.allclose(flipped("2025-07"), first[hit])       # and so is the one after it


def test_too_little_history_is_refused():
    with pytest.raises(Exception, match="SECOND_STAGE_DISPLAY_HISTORY"):
        display.stage_add(_history(), ["x"], targets=("2025-07",))


def _table(races=30, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for half in ("2026-01-01", "2026-07-01"):
        for r in range(races):
            s = rng.normal(size=5)
            p = np.exp(s) / np.exp(s).sum()
            order = np.argsort(-(s + rng.gumbel(size=5)))
            for i in range(5):
                row = {"race_date": half[:8] + "15", "race_id": f"{half[5:7]}{r:03d}", "horse_id": f"{half}-{r}-{i}",
                       "horse_number": str(i + 1), "win": int(order[0] == i), "top2": int(i in order[:2]),
                       "top3": int(i in order[:3]), "half": half, "track": "turf", "s": s[i]}
                for arm in display.ARMS:
                    row.update({f"{arm}_{HEADS[0]}": p[i], f"{arm}_{HEADS[1]}": min(0.97, 1.7 * p[i]),
                                f"{arm}_{HEADS[2]}": min(0.98, 2.2 * p[i])})
                rows.append(row)
    return pd.DataFrame(rows)


def test_on_display_adds_the_stage_with_the_confirmation_weights():
    table = _table()
    centered = table.s - table.groupby("race_id").s.transform("mean")
    by_key = dict(zip(display._key(table), centered, strict=True))
    pair, weights, _ = display.on_display(table, by_key, "cand")
    assert weights[HEADS[0]]["2026-01"] == 0.5 and weights[HEADS[2]]["2026-01"] == 0.3
    first = table.half.eq("2026-01-01")
    score = np.log(table.loc[first, f"cand_{HEADS[0]}"]) + 0.5 * centered[first]
    expected = np.exp(score) / np.exp(score).groupby(table.race_id[first]).transform("sum")
    assert np.allclose(pair.loc[first, f"cand_{HEADS[0]}"], expected)
    assert np.allclose(pair[f"now_{HEADS[0]}"], table[f"cand_{HEADS[0]}"])
    assert (pair[f"cand_{HEADS[0]}"] <= pair[f"cand_{HEADS[1]}"] + 1e-12).all()
    assert (pair[f"cand_{HEADS[1]}"] <= pair[f"cand_{HEADS[2]}"] + 1e-12).all()


def test_rows_without_a_stage_or_with_another_field_are_refused():
    table = _table()
    centered = table.s - table.groupby("race_id").s.transform("mean")
    by_key = dict(zip(display._key(table), centered, strict=True))
    missing = dict(list(by_key.items())[1:])
    with pytest.raises(Exception, match="SECOND_STAGE_DISPLAY_ROWS_WITHOUT_STAGE"):
        display.on_display(table, missing, "cand")
    with pytest.raises(Exception, match="SECOND_STAGE_DISPLAY_FIELD_MISMATCH"):
        display.on_display(table.iloc[1:], by_key, "cand")
