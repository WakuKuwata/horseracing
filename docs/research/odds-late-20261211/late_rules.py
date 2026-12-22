"""Explicitly exploratory combinations and frozen front-runner comparisons."""

import pandas as pd
from adapt_select import pick
from home_raw import s
from late_raw import OUT

MAIN = "ABC"


def masks(x):
    r = pd.read_parquet(OUT / "flags.parquet")
    keys = dict(
        A="r67.clock.other",
        B="r67.speed.value",
        C="r47.fade.other",
        wide="r67.clock.any",
        price="r67.clock.value",
        allrank="r47.clock.value",
        mid="r67.speed.mid",
    )
    keys.update(
        {
            "pre" + k[1:]: v[0]
            for k, v in s.eh.read(OUT / "selection.json")["picks"].items()
        }
    )
    m = {k: r[v] for k, v in keys.items()}

    def add(f, g):
        return f | (g & ~x.race_id.isin(x.race_id[f]))

    for k in ["AB", "ABC", "wideB", "wideBC", "BC", "AC"]:
        m[k] = add(m[k[:-1]], m[k[-1]])
    m["incrementB"] = m["AB"] & ~m["A"]
    m["incrementC"] = m["ABC"] & ~m["AB"]
    valid = x.focus & x.experience & x.d_rank.ge(6)

    def rule(th=1, rank=5, score="p_late_combined"):
        return pick(
            x, valid & x.max_clock_top.ge(th) & x.pos_fastest.le(rank), score
        ) & x.hill.eq(0)

    assert m["A"].equals(rule())
    assert m["B"].equals(
        pick(x, valid & x.late_fastest_avg.gt(0), "p_late_combined")
        & x.consensus_ev.ge(1)
    )
    for th in [0.6, 0.8, 1, 1.2, 1.4]:
        m["test_A" + str(th)] = rule(th)
    for rank in [3, 4, 6, 7]:
        m["test_rank" + str(rank)] = rule(rank=rank)
    for th in [0.8, 0.9, 1.1, 1.2]:
        m["test_B" + str(th)] = pick(
            x, valid & x.late_fastest_avg.gt(0), "p_late_combined"
        ) & x.consensus_ev.ge(th)
    m["test_Aold"] = rule(score="p_late_prior")
    m["test_Bold"] = pick(
        x, valid & x.late_fastest_avg.gt(0), "p_late_prior"
    ) & x.consensus_ev.ge(1)
    return m
