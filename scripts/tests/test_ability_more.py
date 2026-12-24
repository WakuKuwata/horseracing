"""The other measures and the people solved over every run at once: the solution, its window, the controls, and the rule."""

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import ability as A
from scripts.stable_base2007 import ability_more as AM
from scripts.stable_base2007 import ability_more_measure as MM

SETTING = {"half": 365.0, "horse": .5, "surface": 1., "jockey": 20., "trainer": 80.}


def _runs(races=60, seed=5):
    rng, rows = np.random.default_rng(seed), []
    speed, hand = rng.normal(0, .5, 12), {"a": .6, "b": -.6, "c": 0.}
    for i in range(races):
        for h in rng.permutation(12)[:6]:
            j = "abc"[rng.integers(3)]
            rows.append((100 + 5 * i, f"R{i:03d}", f"H{h:02d}", 1 + i % 2, j, "xy"[h % 2], speed[h] + hand[j] + .3 * (i % 7) + rng.normal(0, .05)))
    r = pd.DataFrame(rows, columns=["day", "race_id", "horse_id", "track_code", "jockey_id", "trainer_id", "gap"])
    return r.assign(last3f=r.gap, early=r.gap / 3, ten=r.gap * 2)


def test_people_is_the_weighted_ridge_with_a_free_level_per_race():
    r, d = _runs(), 395
    s = AM.scores(r, "people", SETTING, [d])
    use, day = r.loc[r.day <= d - 7], r.loc[r.day == d]
    hold = [("horse_id", .5), ("surface", 1.), ("jockey_id", 20.), ("trainer_id", 80.)]
    full = r.assign(surface=r.horse_id + r.track_code.astype(str))
    names = [(k, v) for k, _ in hold for v in sorted(full[k].unique())]
    x = lambda t: np.column_stack([full.loc[t.index, k].eq(v).to_numpy(float) for k, v in names])  # noqa: E731
    race = pd.get_dummies(use.race_id).to_numpy(float)
    w, z = .5 ** ((d - use.day.to_numpy()) / 365), np.column_stack([x(use), race])
    held = np.r_[[dict(hold)[k] for k, _ in names], np.zeros(race.shape[1])]
    b = np.linalg.solve((z * w[:, None]).T @ z + np.diag(held), z.T @ (w * use.gap))[:len(names)]
    np.testing.assert_allclose(s[r.day.eq(d).to_numpy()], x(day) @ b, atol=1e-5)
    assert np.isnan(s[~r.day.eq(d).to_numpy()]).all()


@pytest.mark.parametrize("arm", AM.ARMS)
def test_nothing_later_than_seven_days_before_is_read(arm):
    r, d = _runs(), 395
    first = AM.scores(r, arm, SETTING, [d])
    late = r.day > d - 7
    other = r.assign(**{k: r[k].where(~late, 99.) for k in ("gap", "last3f", "early", "ten")})
    np.testing.assert_array_equal(AM.scores(other, arm, SETTING, [d]), first)


def test_a_measure_equals_the_ability_of_the_same_numbers_and_the_control_ignores_the_rivals():
    r, d = _runs(), 395
    now = r.day.eq(d).to_numpy()
    np.testing.assert_allclose(AM.scores(r, "late", SETTING, [d])[now], A.scores(r, "plain", SETTING, [d])[now], atol=1e-9)
    np.testing.assert_allclose(AM.scores(r, "late_own", SETTING, [d])[now], A.scores(r, "own", SETTING, [d])[now], atol=1e-9)
    assert np.abs(AM.scores(r, "late_own", SETTING, [d]) - AM.scores(r, "late", SETTING, [d]))[now].max() > 1e-2


def _part(d, low=None, high=None):
    return {m: {"delta": d, "ci95": [d - .001 if low is None else low, d + .001 if high is None else high]} for m in MM.R.METRICS}


def test_the_rule_needs_the_wider_interval_the_years_the_registered_rows_and_the_control():
    good, bad = _part(-.002), _part(.0001)
    own = {"versus_base": good, "turf": good, "dirt": good}
    years = {str(y): good for y in range(4)}
    assert MM.passes(own, own, years, good) and MM.passes(own, own, years, None)
    assert not MM.passes({**own, "versus_base": _part(-.002, high=-.0002)}, own, years, good)
    assert not MM.passes(own, {"versus_base": bad}, years, good)
    assert not MM.passes(own, own, {**years, "0": bad, "1": bad}, good)
    assert not MM.passes(own, own, years, bad)
    assert not MM.passes({**own, "dirt": _part(.002)}, own, years, good)


def test_every_form_starts_from_the_present_ability():
    t = pd.DataFrame({"race_id": ["a"] * 3, "horse_id": list("xyz")})
    tables = {k: t.assign(ability=[1., 2., 3. + i]) for i, k in enumerate(("plain", *AM.ARMS))}
    x = MM.columns(t, tables, MM.FORMS["front"])
    np.testing.assert_allclose(x.T, [[-1, 0, 1], [-5 / 3, -2 / 3, 7 / 3], [-2, -1, 3]])
    assert set(MM.CONTROL) | {"people"} == set(MM.CANDIDATES) and all(k in MM.FORMS for k in MM.CONTROL.values())
