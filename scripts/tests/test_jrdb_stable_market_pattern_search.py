from dataclasses import replace

import numpy as np

from scripts.jrdb_archive200 import stable_market_pattern_search as search


def _race():
    win = (
        (1, 0.50, 3.0, 1, 2),
        (2, 0.32, 2.5, 2, 1),
        (3, 0.18, 6.0, 3, 3),
    )
    bets = tuple(
        search.roi.Ticket(number, kind, p, price, price, 0, False, rank, favorite)
        for number, chance, odds, rank, favorite in win
        for kind, p, price in (("win", chance, odds), ("place", 1.0, 1.1))
    )
    shape = {1: (0.83, 1.0), 2: (0.69, 1.0), 3: (0.48, 1.0)}
    return bets, shape


def _signature(choices):
    return [tuple((t.number, t.market) for t in choice) for choice in choices]


def test_grid_covers_all_proposals_and_ignores_settled_payouts():
    bets, shape = _race()
    choices = _signature(search._picks(bets, shape, {}))
    after_result = tuple(replace(t, payout=9000, refunded=True) for t in bets)

    assert len(choices) == len(search.proposals()) == 1200
    assert choices == _signature(search._picks(after_result, shape, {}))


def test_choice_can_use_model_strength_and_market_without_displayed_ev():
    bets, shape = _race()
    by_rule = {
        (rule["family"], str(rule["level"]), rule["market"], rule["portfolio"]): pick
        for rule, pick in zip(
            search.proposals(),
            _signature(search._picks(bets, shape, {})),
            strict=True,
        )
    }
    assert by_rule["rank_agreement", "1", "win", "best_one"] == ()
    assert by_rule["rank_agreement", "2", "win_and_place", "best_one"] == (
        (1, "win"),
        (1, "place"),
    )
    assert by_rule[
        "modest_market_discount", "2", "choose_market_by_model", "best_one"
    ] == ((1, "win"),)
    assert by_rule["market_over_model", "3", "choose_market_by_model", "best_one"] == (
        (2, "place"),
    )


def test_rank_controls_keep_races_and_ticket_types_fixed():
    bets, shape = _race()
    bets = tuple(
        replace(
            t,
            payout={(1, "place"): 110, (2, "place"): 180}.get((t.number, t.market), 0),
        )
        for t in bets
    )
    race = search.roi.Race("2025-01-05", "race", bets, {})
    rows = [(race, shape, {})]
    grid = search.proposals()
    stats = search._economics(rows, grid, "ten_am", None)
    idx = next(
        i
        for i, rule in enumerate(grid)
        if (rule["family"], rule["level"], rule["market"], rule["portfolio"])
        == ("rank_agreement", 2, "win_and_place", "best_one")
    )
    results = search._matching_rank_results(
        rows, stats, [idx], np.asarray([race.day]), {"2025": np.asarray([True])}
    )[idx]

    assert results["model_rank"]["2025"]["tickets"] == 2
    assert results["market_rank"]["2025"]["tickets"] == 2
    assert results["model_rank"]["2025"]["paid_yen"] == 110
    assert results["market_rank"]["2025"]["paid_yen"] == 180
