"""Single-layer interventions on the same time-ordered end5 forecasts."""

from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from .dirt_end5_fit import (
    d,
    ri,
    g,
    c,
    K,
    DAYS,
    OUT,
    OLD,
    up,
    LAYERS,
    save,
    read,
    prior,
    cols,
)

RULES = {"control": [3] * 4, "vintage": [0] * 4}
for age in [0, 1, 2]:
    for i, name in enumerate(LAYERS):
        RULES[f"{name}_{age}"] = [age if j == i else 3 for j in range(4)]
    if age:
        RULES[f"all_{age}"] = [age] * 4


def get_model(fit, windows):
    return d.stock._from_weights(
        {
            k: (fit["windows"][str(n)]["coeff"] if n else fit["vintage"])[k]
            for k, n in zip(LAYERS, windows, strict=True)
        }
    )


def batch(rows, tag, cards, opp, form, fit):
    # Cache identical prefixes. No cross-race or cross-date reuse.
    panel = ri.v.frame(rows, rows[d.cols(tag)].to_numpy(float))
    card, x8, x9 = g.dirt.parents._project(panel, cards)
    alternate, probe8, probe9 = g.dirt.parents._project(
        panel, cards.assign(**d.f.parent.ODDS_PROBES)
    )
    np.testing.assert_array_equal(x8, probe8)
    np.testing.assert_array_equal(x9, probe9)
    draws, pace, opponents = {}, {}, {}
    results = {}
    for arm, seq in RULES.items():
        coef = get_model(fit, seq)
        a, b, other = tuple(seq[:1]), tuple(seq[:2]), tuple(seq[:3])
        if a not in draws:
            draws[a] = g.dirt.parents._draw(card, panel, coef.draw)
        if b not in pace:
            v9 = g.dirt._pace(panel, card, draws[a], coef.pace)
            terms = g._opponent(v9, card, opp)
            np.testing.assert_array_equal(terms, g._opponent(v9, alternate, opp))
            pace[b] = (v9, terms)
        v9, terms = pace[b]
        if other not in opponents:
            opponents[other] = g._pool(v9, terms, coef.opponent)
        v12 = opponents[other]
        v13, _ = g.incident._outcome(v12, form, g.incident.EXPECTED_RULE, coef.incident)
        panel.check(v13)
        results[arm] = dict(v8=draws[a], v9=v9.p, v12=v12.p, v13=v13)
    return results


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    proof = read("fit")
    assert c.file_sha(OUT / "upstream.parquet") == proof["sha"]
    save(
        "rules", dict(fit=proof["sha256"], rules=RULES, code=c.file_sha(Path(__file__)))
    )
    part = pd.read_parquet(OUT / "upstream.parquet")
    cards, _, _, opp, form = d.load()
    anchor = pd.read_parquet(OLD / "ablation/zero.parquet")
    assert prior()["up_sha"] == read("plan")["prior"]
    files = {}
    for key in DAYS:
        path = OUT / (key + ".parquet")
        fit = proof["folds"][key]
        end = up.cuts(key)[2]
        rows = part[part.race_date.between(key, end, inclusive="left")].reset_index(
            drop=True
        )
        before, after = (
            batch(rows, t, cards, opp, form, fit) for t in ("before", "v7")
        )
        base = rows[K].copy()
        series = {}
        for arm, scores in after.items():
            q = ri.v.projections(rows, before[arm]["v13"], scores["v13"])
            q["opp_shift"] = scores["v12"][:, 0] - scores["v9"][:, 0]
            q["opp_top2_shift"] = scores["v12"][:, 1] - scores["v9"][:, 1]
            q["conversion_shift"] = q.new_win - q.base_win
            for field in up.FIELDS:
                series[arm + "_" + field] = q[field]
        result = base.join(pd.DataFrame(series)).sort_values(K).reset_index(drop=True)
        ref = anchor[anchor.race_date.between(key, end, inclusive="left")]
        np.testing.assert_array_equal(result[K], ref[K])
        np.testing.assert_array_equal(
            result[["control_" + k for k in up.FIELDS]], ref[up.FIELDS]
        )
        result.to_parquet(path, index=False)
        files[key] = c.file_sha(path)
        print(key, len(result), flush=True)
    save(
        "replay", dict(rules=read("rules")["sha256"], files=files, odds_invariant=True)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
