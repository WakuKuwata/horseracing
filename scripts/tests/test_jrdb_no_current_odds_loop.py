from scripts.jrdb_archive200 import no_current_odds_loop as loop


def test_adaptive_proposals_keep_whole_field_and_use_only_allowed_features():
    registry = {
        "blocks": {
            key: {"label": label, "columns": list(cols)}
            for key, (label, cols) in loop.BLOCKS.items()
        },
        "width": loop.WIDTH,
        "params": loop.rank.PARAMS,
        "trees": 100,
        "recent_window": 6,
        "deployment_scope": {"all": "whole field", "middle": "unused"},
    }
    initial = loop.proposals(registry, [])
    assert len(initial) == 3
    feedback = [
        {**v, "phase": "screen", "delta_nll": -i, "better_years": 1}
        for i, v in enumerate(initial)
    ]
    next_round = loop.proposals(registry, feedback)
    assert len(next_round) == 3
    assert {v["id"] for v in initial}.isdisjoint(v["id"] for v in next_round)
    assert all(v["config"]["scope"] == "all" for v in initial + next_round)
    assert all(not col.startswith("current_") for col in loop.BASE)
