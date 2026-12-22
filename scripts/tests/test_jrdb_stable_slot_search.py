import datetime as dt
import itertools

import numpy as np

from scripts.jrdb_archive200 import stable_slot_search as search


def test_stage_specific_marginals_match_explicit_ordered_finishes():
    sizes = np.array([5, 8])
    temps = [0.82, 1.1, 1.3]
    base = np.linspace(-1, 1, sizes.sum())
    scores = [base, -base, np.sin(base)]
    actual = search._marginals(scores, sizes, temps)
    expected = np.zeros_like(actual)
    offset = 0
    for n in sizes:
        field = np.arange(offset, offset + n)
        weights = np.array(
            [np.exp(s[field] / t) for s, t in zip(scores, temps, strict=True)]
        )
        for order in itertools.permutations(range(n), 3):
            available = set(range(n))
            probability = 1.0
            for stage, horse in enumerate(order):
                probability *= weights[stage, horse] / sum(
                    weights[stage, list(available)]
                )
                available.remove(horse)
            for position, horse in enumerate(order):
                expected[field[horse], position:] += probability
        offset += n
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_tyb_requires_a_complete_field_at_the_declared_post():
    post = dt.datetime(2026, 11, 30, 15, 25, tzinfo=search.morning.JST)
    field = {n: {"cancelled": False, "post_time": post.time()} for n in (1, 2, 3)}
    assert search._tyb_matches(field, {1, 2, 3}, post)
    assert not search._tyb_matches(field, {1, 2}, post)
    assert not search._tyb_matches(field, {1, 2, 3}, post + dt.timedelta(minutes=1))
    assert not search._tyb_matches({**field, 4: {"cancelled": None}}, {1, 2, 3}, post)


def test_six_nominal_cutoffs_and_existing_ten_am_race_scope():
    post = dt.datetime(2026, 11, 30, 11, 30, tzinfo=search.morning.JST)
    for slot, clock in {
        "ten_am": (10, 0),
        "t90": (10, 0),
        "t60": (10, 30),
        "t30": (11, 0),
        "t15": (11, 15),
        "t5": (11, 25),
    }.items():
        assert search._deadline(post, search.SLOTS[slot]).time() == dt.time(*clock)
    assert search._deadline(post - dt.timedelta(minutes=1), None) is None
